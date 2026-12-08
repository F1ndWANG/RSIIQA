"""Paper retrieval, citation tracking and read-only model inspection."""

import ast
import io
import json
import os
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from .io import read_json

ARXIV = "https://export.arxiv.org/api/query"
SEMANTIC_SCHOLAR = "https://api.semanticscholar.org/graph/v1/paper/search"
ATOM = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
GITHUB_REPO = re.compile(r"https?://github\.com/([\w.-]+)/([\w.-]+)")
MODEL_TERMS = re.compile(
    r"backbone|patch|sampling|fragment|aggregat|pooling|regression head|architecture|temporal",
    re.IGNORECASE,
)
MODALITY_TERMS = {
    "image": ("image quality assessment", "image quality prediction", "blind image quality", "nr-iqa"),
    "video": ("video quality assessment", "video quality prediction", "blind video quality", "nr-vqa"),
}
DEFAULT_QUERIES = {
    "image": ["image quality assessment", "blind image quality"],
    "video": ["video quality assessment", "blind video quality"],
}


def request_bytes(url, *, data=None, headers=None, limit=2_000_000):
    req = urllib.request.Request(
        url, data=data, headers={"User-Agent": "RSIIQA/0.1", **(headers or {})}
    )
    with urllib.request.urlopen(req, timeout=35) as response:
        body = response.read(limit + 1)
    if len(body) > limit:
        raise ValueError(f"Response exceeded {limit} bytes from {urllib.parse.urlsplit(url).hostname}")
    return body


def _clean(value):
    return " ".join((value or "").split())


def _arxiv_id(value):
    return re.sub(r"v\d+$", "", value.split("/abs/")[-1].strip())


def parse_arxiv(body):
    records = []
    for entry in ET.fromstring(body).findall("a:entry", ATOM):
        versioned = entry.findtext("a:id", "", ATOM).split("/abs/")[-1].strip()
        identifier = _arxiv_id(versioned)
        title = _clean(entry.findtext("a:title", "", ATOM))
        if not identifier or not title:
            continue
        records.append({
            "id": f"arxiv:{identifier}",
            "title": title,
            "url": f"https://arxiv.org/abs/{versioned}",
            "versioned_arxiv_id": versioned,
            "abstract": _clean(entry.findtext("a:summary", "", ATOM)),
            "doi": _clean(entry.findtext("x:doi", "", ATOM)).lower(),
            "published": _clean(entry.findtext("a:published", "", ATOM))[:10],
            "source": "arxiv",
        })
    return records


def _semantic_papers(query, limit):
    params = urllib.parse.urlencode({
        "query": query, "limit": limit,
        "fields": "title,abstract,url,year,externalIds",
    })
    headers = {}
    if os.getenv("SEMANTIC_SCHOLAR_API_KEY"):
        headers["x-api-key"] = os.environ["SEMANTIC_SCHOLAR_API_KEY"]
    body = json.loads(request_bytes(f"{SEMANTIC_SCHOLAR}?{params}", headers=headers))
    papers = []
    for paper in body["data"]:
        ids = paper.get("externalIds") or {}
        arxiv = ids.get("ArXiv")
        paper_id = paper.get("paperId")
        if not paper_id:
            continue
        papers.append({
            "id": f"arxiv:{_arxiv_id(arxiv)}" if arxiv else f"s2:{paper_id}",
            "title": _clean(paper.get("title")),
            "url": f"https://arxiv.org/abs/{_arxiv_id(arxiv)}" if arxiv else
                   f"https://www.semanticscholar.org/paper/{paper_id}",
            "abstract": _clean(paper.get("abstract")),
            "doi": (ids.get("DOI") or "").lower(),
            "published": str(paper.get("year") or ""),
            "source": "semantic_scholar",
        })
    return papers


def _deduplicate(papers):
    seen = {}
    output = []
    for paper in papers:
        keys = [paper["id"], "title:" + re.sub(r"[^\w]", "", paper["title"].casefold())]
        if paper.get("doi"):
            keys.append("doi:" + paper["doi"])
        matches = [seen[key] for key in keys if key in seen]
        if matches:
            existing = matches[0]
            if paper.get("modules"):
                existing["modules"] = paper["modules"]
            for key in ("doi", "published", "abstract", "versioned_arxiv_id"):
                if paper.get(key) and not existing.get(key):
                    existing[key] = paper[key]
        else:
            existing = paper
            output.append(existing)
        for key in keys:
            seen[key] = existing
    return output


def search_papers(study):
    settings = study.research
    providers = settings.get("providers", [])
    queries = settings.get("queries") or DEFAULT_QUERIES[study.modality]
    limit = settings.get("results_per_query", 6)
    records = []
    searches = []
    last_arxiv_request = None
    for provider in providers:
        for query in queries:
            entry = {"provider": provider, "query": query}
            try:
                if provider == "arxiv":
                    if last_arxiv_request is not None:
                        time.sleep(max(0, 3 - (time.monotonic() - last_arxiv_request)))
                    last_arxiv_request = time.monotonic()
                    params = urllib.parse.urlencode({
                        "search_query": 'all:"' + query.replace('"', '') + '"',
                        "max_results": limit, "sortBy": "relevance",
                    })
                    found = parse_arxiv(request_bytes(f"{ARXIV}?{params}"))
                else:
                    found = _semantic_papers(query, limit)
                entry["returned"] = len(found)
                records.extend(found)
            except (OSError, ValueError, KeyError, ET.ParseError) as error:
                entry["error"] = str(error)
            searches.append(entry)

    terms = MODALITY_TERMS[study.modality]
    relevant = [
        paper for paper in records if paper["title"] and any(
            term in f"{paper['title']} {paper['abstract']}".casefold() for term in terms
        )
    ]
    curated = [
        {**paper, "source": "bundled_catalog"} for paper in read_json(Path(__file__).with_name("catalog.json"))
        if paper["modality"] == study.modality
    ]
    papers = _deduplicate(relevant + curated)
    return papers, searches


def _paper_pages(paper):
    from pypdf import PdfReader

    identifier = paper.get("versioned_arxiv_id", paper["id"].removeprefix("arxiv:"))
    if not re.fullmatch(r"(?:\d{4}\.\d{4,5}|[a-z.-]+/\d{7})(?:v\d+)?", identifier):
        return []
    content = request_bytes(f"https://arxiv.org/pdf/{identifier}", limit=25_000_000)
    with io.BytesIO(content) as stream:
        reader = PdfReader(stream)
        return [(i, (page.extract_text() or "")[:18_000])
                for i, page in enumerate(reader.pages[:20], 1)]


def _source_files(owner, repo, headers):
    root = f"https://api.github.com/repos/{owner}/{repo}"
    commits = json.loads(request_bytes(f"{root}/commits?per_page=1", headers=headers))
    commit = commits[0]["sha"]
    tree_sha = commits[0]["commit"]["tree"]["sha"]
    if not re.fullmatch(r"[0-9a-f]{40}", commit) or not re.fullmatch(r"[0-9a-f]{40}", tree_sha):
        raise ValueError("Invalid GitHub revision")
    tree = json.loads(request_bytes(f"{root}/git/trees/{tree_sha}?recursive=1", headers=headers,
                                   limit=6_000_000))
    paths = [
        item["path"] for item in tree["tree"]
        if item["type"] == "blob" and 0 < item.get("size", 0) <= 180_000
        and re.search(r"(?:model|backbone|head|sampl|dataset|config|options)", item["path"], re.I)
        and item["path"].endswith((".py", ".yml", ".yaml"))
        and not any(part.startswith(".") for part in item["path"].split("/"))
    ]
    return commit, sorted(paths, key=lambda path: (
        not path.endswith((".yaml", ".yml")), len(path.split("/")), path
    ))


def _symbols(source, path):
    if path.endswith(".py"):
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return []
        relevant = [
            (node.name, node.lineno) for node in tree.body
            if isinstance(node, ast.ClassDef) and (
                MODEL_TERMS.search(node.name) or "model" in path.lower()
            )
        ]
        relevant.extend(
            (node.name, node.lineno) for node in tree.body
            if isinstance(node, ast.FunctionDef) and MODEL_TERMS.search(node.name)
        )
        return relevant[:6]
    return [
        (line.strip()[:140], i) for i, line in enumerate(source.splitlines(), 1)
        if ":" in line and not line.lstrip().startswith("#") and MODEL_TERMS.search(line)
    ][:6]


def _inspect_repo(owner, repo):
    if not all(re.fullmatch(r"[A-Za-z0-9_.-]+", part) and part not in {".", ".."} for part in (owner, repo)):
        raise ValueError("Invalid GitHub repository name")
    headers = {}
    if os.getenv("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"
    commit, paths = _source_files(owner, repo, headers)
    modules = []
    selected = [path for path in paths if path.endswith(".py")][:3]
    selected.extend(path for path in paths if path.endswith((".yml", ".yaml")))
    for path in selected[:5]:
        escaped = urllib.parse.quote(path)
        root = f"https://raw.githubusercontent.com/{owner}/{repo}/{commit}/{escaped}"
        source = request_bytes(root, limit=200_000).decode("utf-8", errors="replace")
        for symbol, line in _symbols(source, path):
            modules.append({
                "name": symbol,
                "input": None,
                "output": None,
                "evidence": f"https://github.com/{owner}/{repo}/blob/{commit}/{escaped}#L{line}",
                "status": "source declaration located",
            })
    return modules


def model_cards(study, papers):
    settings = study.research
    count = settings.get("full_text_limit", 0)
    if count:
        try:
            import pypdf  # noqa: F401
        except ImportError as error:
            raise ValueError("Install rsiiqa[papers] to enable full-text inspection") from error
    cards = []
    for index, paper in enumerate(papers):
        modules = list(paper.get("modules", []))
        evidence = []
        errors = []
        pages = [(None, paper["abstract"])]
        if index < count and paper["id"].startswith("arxiv:") and paper["source"] != "bundled_catalog":
            try:
                pages.extend(_paper_pages(paper))
            except (OSError, ValueError) as error:
                errors.append(f"PDF: {error}")
            except pypdf.errors.PdfReadError as error:
                errors.append(f"PDF: {error}")
        for page, prose in pages:
            for sentence in re.split(r"(?<=[.!?])\s+", _clean(prose)):
                if MODEL_TERMS.search(sentence) and len(sentence) >= 32:
                    evidence.append({
                        "text": sentence[:350],
                        "source": paper["url"] if page is None else
                                  f"https://arxiv.org/pdf/{paper.get('versioned_arxiv_id', paper['id'][6:])}#page={page}",
                        "status": "paper excerpt" if page is not None else (
                            "curated summary" if paper["source"] == "bundled_catalog" else "abstract"
                        ),
                    })
            if len(evidence) >= 8:
                break
        if settings.get("inspect_github", False) and index < max(count, 3):
            matches = GITHUB_REPO.findall("\n".join(page for _, page in pages))
            if matches:
                owner, repo = matches[0]
                try:
                    modules.extend(_inspect_repo(owner, repo.removesuffix(".git").rstrip(".")))
                except (OSError, ValueError, KeyError, IndexError) as error:
                    errors.append(f"GitHub: {error}")
        cards.append({
            "paper_id": paper["id"], "title": paper["title"], "source": paper["source"],
            "url": paper["url"], "evidence": evidence[:8], "modules": modules, "errors": errors,
        })
    return cards
