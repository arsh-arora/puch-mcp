# student_research_puch_user_mcp.py
from __future__ import annotations
import asyncio, base64, io, json, os, re, time, csv
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import httpx

from fastmcp import FastMCP, Context
from fastmcp.server.auth.providers.bearer import BearerAuthProvider, RSAKeyPair
from mcp.server.auth.provider import AccessToken
from mcp import ErrorData, McpError
from mcp.types import INVALID_PARAMS, INTERNAL_ERROR
from pydantic import BaseModel, Field
from urllib.parse import quote_plus

# --------- config ---------
from dotenv import load_dotenv
load_dotenv()

AUTH_TOKEN = os.environ.get("AUTH_TOKEN")
MY_NUMBER = os.environ.get("MY_NUMBER")
assert AUTH_TOKEN, "Please set AUTH_TOKEN in your .env file"
assert MY_NUMBER is not None, "Please set MY_NUMBER in your .env file"

OPENALEX_MAILTO = os.getenv("OPENALEX_MAILTO", "")
UNPAYWALL_EMAIL = os.getenv("UNPAYWALL_EMAIL", OPENALEX_MAILTO or "contact@example.com")

OA = "https://api.openalex.org"
DOI_RE = re.compile(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+", re.I)
ARXIV_RE = re.compile(r"(?:(?:arxiv\.org/(?:abs|pdf)/)?)(\d{4}\.\d{4,5})(?:v\d+)?", re.I)

# --------- auth like the starter, but with puch_user_id extraction ---------
class PuchBearerAuth(BearerAuthProvider):
    """
    Accepts tokens in two modes:
      1) "<AUTH_TOKEN>:<PUCH_USER_ID>"  -> validate secret and set client_id=puch_user_id
      2) "<AUTH_TOKEN>"                 -> validate secret and set client_id="anonymous"
    """
    def __init__(self, secret: str):
        k = RSAKeyPair.generate()
        super().__init__(public_key=k.public_key, jwks_uri=None, issuer=None, audience=None)
        self.secret = secret

    async def load_access_token(self, token: str) -> Optional[AccessToken]:
        if not token:
            return None
        if ":" in token:
            secret, user_id = token.split(":", 1)
            if secret == self.secret:
                return AccessToken(token=token, client_id=user_id, scopes=["*"], expires_at=None)
            return None
        # static token path (no visible user id)
        if token == self.secret:
            return AccessToken(token=token, client_id="anonymous", scopes=["*"], expires_at=None)
        return None

mcp = FastMCP("StudentResearchAgent", auth=PuchBearerAuth(AUTH_TOKEN) if AUTH_TOKEN else None)

# --------- tiny cache + http with polite retries ---------
@dataclass
class CacheEntry: value: Any; expires_at: float
class TTLCache:
    def __init__(self, size:int=1024):
        self._s: Dict[str, CacheEntry] = {}; self._lock = asyncio.Lock(); self._size=size
    async def get(self,k):
        async with self._lock:
            e=self._s.get(k)
            if not e or e.expires_at<time.time():
                self._s.pop(k,None); return None
            return e.value
    async def set(self,k,v,ttl=900):
        async with self._lock:
            if len(self._s)>=self._size:
                for kk in list(self._s.keys())[:max(1,self._size//4)]: self._s.pop(kk,None)
            self._s[k]=CacheEntry(v,time.time()+ttl)
    async def clear(self, prefix: Optional[str]=None)->int:
        async with self._lock:
            ks=list(self._s.keys()) if not prefix else [k for k in self._s.keys() if k.startswith(prefix)]
            [self._s.pop(k,None) for k in ks]; return len(ks)
    def stats(self): return {"items":len(self._s), "capacity":self._size}
cache=TTLCache()

class Http:
    def __init__(self, timeout_s: float = 20.0):
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(timeout_s))
    async def get(self, url, params=None, headers=None, accept_json=True):
        h={"User-Agent":"StudentResearchMCP/1.1","Accept":"application/json" if accept_json else "*/*"}
        if headers: h.update(headers)
        delays=[0.5,1.5,3.5]
        last=None
        for i,d in enumerate(delays):
            try:
                r=await self.client.get(url, params=params, headers=h, follow_redirects=True)
                if r.status_code in (429,) or 500<=r.status_code<600:
                    await asyncio.sleep(d); continue
                r.raise_for_status(); return r
            except httpx.HTTPError as e:
                last=e
                if i<len(delays)-1: await asyncio.sleep(d)
        raise last
    async def aclose(self): await self.client.aclose()
http = Http()

def _require(mod: str, hint: str):
    try:
        return __import__(mod)
    except Exception as e:
        raise McpError(ErrorData(code=INVALID_PARAMS, message=f"Missing dependency '{mod}'. {hint}")) from e

# --------- health/auth/cache tools ---------
@mcp.tool
def health()->dict:
    return {"status":"ok", "cache":cache.stats()}

@mcp.tool
def validate()->str:
    """Return server owner's phone number (Puch requires this)."""
    if not MY_NUMBER:
        raise McpError(ErrorData(code=INTERNAL_ERROR, message="Set MY_NUMBER env var."))
    return str(MY_NUMBER)

@mcp.tool
def whoami(ctx: Context) -> Dict[str, Any]:
    """Return the effective puch_user_id (client_id) and session id."""
    return {"puch_user_id": ctx.client_id, "session_id": ctx.session_id()}

@mcp.tool
def cache_clear(prefix: Optional[str]=Field(default=None))->Dict[str,Any]:
    loop=asyncio.get_event_loop()
    cleared=loop.run_until_complete(cache.clear(prefix))
    return {"cleared":cleared, "remaining":cache.stats()["items"]}

# --------- Wikipedia ---------
@mcp.tool
async def wiki_summary(term: str, lang: str="en")->Dict[str,Any]:
    url=f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{quote_plus(term)}"
    ck=json.dumps(["wiki_summary",lang,term])
    c=await cache.get(ck)
    if c: return c
    r=await http.get(url)
    j=r.json()
    out={"title":j.get("title"),"extract":j.get("extract"),
         "url":j.get("content_urls",{}).get("desktop",{}).get("page"),
         "thumbnail":j.get("thumbnail",{}).get("source"),
         "source":{"api":"wikipedia","url":url}}
    await cache.set(ck,out,ttl=6*3600)
    return out

# --------- OpenAlex ---------
def _oa(extra=None):
    p={"mailto":OPENALEX_MAILTO} if OPENALEX_MAILTO else {}
    if extra: p.update(extra); return p
    return p

@mcp.tool
async def openalex_search(q: str, per_page: int=25, page: int=1)->Dict[str,Any]:
    params=_oa({"search":q, "per_page":per_page, "page":page})
    ck=json.dumps(["oa_search",params],sort_keys=True)
    c=await cache.get(ck)
    if c: return c
    r=await http.get(f"{OA}/works", params=params)
    items=[]
    for w in r.json().get("results",[]):
        items.append({
            "id": w.get("id"),
            "doi": (w.get("ids",{}).get("doi") or "").replace("https://doi.org/","") or None,
            "title": w.get("title"),
            "authors": [a.get("author",{}).get("display_name") for a in w.get("authorships",[]) if a.get("author")],
            "publication_year": w.get("publication_year"),
            "cited_by_count": w.get("cited_by_count"),
            "landing_page_url": (w.get("primary_location") or {}).get("landing_page_url"),
            "pdf_url": (w.get("primary_location") or {}).get("pdf_url"),
            "related_works": w.get("related_works") or [],
            "source":{"api":"openalex","url":f"{OA}/works"}
        })
    out={"results":items}
    await cache.set(ck,out,ttl=15*60)
    return out

@mcp.tool
async def openalex_get(id_or_doi: str)->Dict[str,Any]:
    if DOI_RE.search(id_or_doi):
        url=f"{OA}/works/doi:{id_or_doi}"
    else:
        wid=id_or_doi.split("/")[-1]
        if not wid.startswith("W"): wid=f"W{wid}"
        url=f"{OA}/works/{wid}"
    r=await http.get(url, params=_oa({}))
    w=r.json()
    return {
        "id": w.get("id"),
        "doi": (w.get("ids",{}).get("doi") or "").replace("https://doi.org/","") or None,
        "title": w.get("title"),
        "authors": [a.get("author",{}).get("display_name") for a in w.get("authorships",[]) if a.get("author")],
        "publication_year": w.get("publication_year"),
        "cited_by_count": w.get("cited_by_count"),
        "landing_page_url": (w.get("primary_location") or {}).get("landing_page_url"),
        "pdf_url": (w.get("primary_location") or {}).get("pdf_url"),
        "related_works": w.get("related_works") or [],
        "source":{"api":"openalex","url":url}
    }

@mcp.tool
async def openalex_related(id_or_doi: str, n: int=12)->List[Dict[str,Any]]:
    base=await openalex_get(id_or_doi)
    rel=base.get("related_works") or []
    if not rel: return []
    url=f"{OA}/works"
    params=_oa({"filter":"id:"+"|".join(rel[:n])})
    r=await http.get(url, params=params)
    out=[]
    for w in r.json().get("results",[])[:n]:
        out.append({
            "id": w.get("id"),
            "doi": (w.get("ids",{}).get("doi") or "").replace("https://doi.org/","") or None,
            "title": w.get("title"),
            "authors": [a.get("author",{}).get("display_name") for a in w.get("authorships",[]) if a.get("author")],
            "cited_by_count": w.get("cited_by_count"),
            "source":{"api":"openalex","url":url}
        })
    return out

# --------- Unpaywall (best free PDF) ---------
@mcp.tool
async def unpaywall_best_pdf(doi: str)->Dict[str,Any]:
    if not UNPAYWALL_EMAIL:
        raise McpError(ErrorData(code=INTERNAL_ERROR, message="Set UNPAYWALL_EMAIL env var."))
    url=f"https://api.unpaywall.org/v2/{quote_plus(doi)}"
    r=await http.get(url, params={"email":UNPAYWALL_EMAIL})
    data=r.json()
    best=(data.get("best_oa_location") or {}) or {}
    pdf=best.get("url_for_pdf") or (best.get("url") if (best.get("host_type") in ("publisher","repository")) else None)
    return {"pdf_url": pdf, "is_oa": bool(pdf), "host_type": best.get("host_type"), "source":{"api":"unpaywall","url":url}}

# --------- PDF helpers (optional deps) ---------
async def _resolve_pdf_url(source:str)->str:
    if source.lower().endswith(".pdf") or source.startswith("http"):
        return source
    if DOI_RE.search(source):
        r = await unpaywall_best_pdf(source)
        if not r.get("pdf_url"): raise McpError(ErrorData(code=INVALID_PARAMS, message="No OA PDF via Unpaywall"))
        return r["pdf_url"]
    m=ARXIV_RE.search(source)
    if m: return f"https://arxiv.org/pdf/{m.group(1)}.pdf"
    raise McpError(ErrorData(code=INVALID_PARAMS, message="Provide a PDF URL, DOI, or arXiv ID"))

async def _get_pdf_bytes(pdf_url:str)->bytes:
    ck=json.dumps(["pdf",pdf_url])
    c=await cache.get(ck)
    if c: return c
    r=await http.get(pdf_url, headers={"Accept":"application/pdf"}, accept_json=False)
    content=r.content
    await cache.set(ck,content,ttl=24*3600)
    return content

def _png_b64(pil_img)->str:
    from PIL import Image as _Image
    buf=io.BytesIO(); pil_img.save(buf, format="PNG"); return base64.b64encode(buf.getvalue()).decode("ascii")

@mcp.tool
async def pdf_preview(source: str, pages: List[int]=[1], dpi: int=150)->Dict[str,Any]:
    fitz = _require("fitz", "Install 'pymupdf': uv pip install pymupdf")
    from PIL import Image as _Image
    url = await _resolve_pdf_url(source)
    pdf = await _get_pdf_bytes(url)
    doc = fitz.open(stream=pdf, filetype="pdf")
    out=[]
    try:
        for p in pages:
            idx=max(0, min(p-1, len(doc)-1))
            mat = fitz.Matrix(dpi/72.0, dpi/72.0)
            pix = doc[idx].get_pixmap(matrix=mat, alpha=False)
            pil=_Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            out.append({"page":idx+1, "image_base64":_png_b64(pil)})
    finally:
        doc.close()
    return {"images":out, "content_type":"image/png", "source":{"pdf_url":url}}

@mcp.tool
async def pdf_text(source: str, max_chars: int=100000)->Dict[str,Any]:
    fitz = _require("fitz", "Install 'pymupdf': uv pip install pymupdf")
    url = await _resolve_pdf_url(source)
    pdf = await _get_pdf_bytes(url)
    doc = fitz.open(stream=pdf, filetype="pdf")
    try:
        text="\n".join([p.get_text("text") for p in doc])
    finally:
        doc.close()
    text=re.sub(r"\s+\n","\n",text)
    if len(text)>max_chars: text=text[:max_chars]
    return {"text":text, "truncated":len(text)>=max_chars, "source":{"pdf_url":url}}

@mcp.tool
async def extract_figures(source: str, max_images: int=12)->Dict[str,Any]:
    fitz = _require("fitz", "Install 'pymupdf': uv pip install pymupdf")
    from PIL import Image as _Image
    url = await _resolve_pdf_url(source)
    pdf = await _get_pdf_bytes(url)
    doc = fitz.open(stream=pdf, filetype="pdf")
    imgs=[]
    try:
        for i in range(len(doc)):
            if len(imgs)>=max_images: break
            for info in doc[i].get_images(full=True):
                if len(imgs)>=max_images: break
                xref=info[0]
                try:
                    base=doc.extract_image(xref)
                    pil=_Image.open(io.BytesIO(base["image"]))
                    imgs.append({"page":i+1, "width":pil.width, "height":pil.height, "image_base64":_png_b64(pil)})
                except Exception: continue
    finally:
        doc.close()
    return {"images":imgs, "count":len(imgs), "content_type":"image/png", "source":{"pdf_url":url}}

# --------- citations ---------
async def _fetch_bibtex(doi:str)->str:
    r=await http.get(f"https://doi.org/{quote_plus(doi)}", headers={"Accept":"application/x-bibtex; charset=utf-8"})
    return r.text.strip()

@mcp.tool
async def bibtex_bulk(ids_or_dois: List[str])->Dict[str,Any]:
    entries=[]
    for s in ids_or_dois:
        try:
            if DOI_RE.search(s):
                entries.append(await _fetch_bibtex(s))
            else:
                w=await openalex_get(s)
                if w.get("doi"): entries.append(await _fetch_bibtex(w["doi"]))
                else: entries.append(f"% No DOI for {s}")
        except Exception as e:
            entries.append(f"% Failed: {s} ({e})")
    return {"bibtex":"\n\n".join(entries), "count":len(entries), "source":{"apis":["openalex","crossref"]}}

# --------- study aid: Anki CSV ---------
@mcp.tool
def anki_make_csv(cards: List[Dict[str,str]])->Dict[str,Any]:
    buf=io.StringIO(newline="")
    writer=csv.writer(buf); writer.writerow(["Front","Back","Tags"])
    for c in cards: writer.writerow([c.get("front","").strip(), c.get("back","").strip(), c.get("tags","").strip()])
    data=buf.getvalue().encode("utf-8")
    b64=base64.b64encode(data).decode("ascii")
    return {"filename":"anki_cards.csv","content_base64":b64,"content_type":"text/csv"}

# --------- user-scoped Library (per puch_user_id via ctx.client_id) ---------
_LIB: Dict[str, Dict[str, Dict[str,Any]]] = {}  # user_id -> work_id -> record

def _uid(ctx: Context)->str:
    return ctx.client_id or "anonymous"

@mcp.tool
async def library_save(work_id_or_doi: str, note: Optional[str]=None, ctx: Context=None)->Dict[str,Any]:
    uid=_uid(ctx)
    w=await openalex_get(work_id_or_doi)
    _LIB.setdefault(uid, {})
    _LIB[uid][w["id"]]= {"work":w, "note":note, "saved_at":int(time.time())}
    return {"saved":w["id"], "user":uid, "count":len(_LIB[uid])}

@mcp.tool
def library_list(ctx: Context=None)->Dict[str,Any]:
    uid=_uid(ctx); items=list((_LIB.get(uid) or {}).values())
    return {"user":uid, "items":items, "count":len(items)}

@mcp.tool
def library_remove(work_id: str, ctx: Context=None)->Dict[str,Any]:
    uid=_uid(ctx); bucket=_LIB.get(uid) or {}
    removed = bool(bucket.pop(work_id, None))
    return {"user":uid, "removed":removed, "remaining":len(bucket)}

# --------- main ---------
async def main():
    port=int(os.getenv("PORT","8087"))
    host=os.getenv("HOST","0.0.0.0")
    
    # Suppress 307 redirect logs and other noise
    import logging
    logging.getLogger("uvicorn.access").setLevel(logging.ERROR)
    logging.getLogger("uvicorn.error").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    
    print(f"🚀 Student Research MCP (Puch user-id mode) at http://{host}:{port}/mcp")
    print("✅ Logging reduced to errors only (307 redirects suppressed)")
    
    # Run with reduced logging
    await mcp.run_async("http", host=host, port=port, log_level="error")

if __name__=="__main__":
    asyncio.run(main())
