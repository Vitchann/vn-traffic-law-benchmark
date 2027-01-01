"""Reference-based diagnostics; not a legal correctness classifier."""
import math,re
from decimal import Decimal,InvalidOperation
from collections import Counter
from .evaluation import tokens, norm, cite_keys, range_keys, overlap, rouge_l

def ngrams(ts,n):
    return Counter(tuple(ts[i:i+n]) for i in range(len(ts)-n+1))

def bleu_counts(candidate, reference):
    a,b=tokens(candidate),tokens(reference)
    out={'candidate_tokens':len(a),'reference_tokens':len(b)}
    for n in range(1,5):
        ca,cb=ngrams(a,n),ngrams(b,n)
        out[f'match_{n}']=sum((ca&cb).values())
        out[f'total_{n}']=sum(ca.values())
    return out

def bleu_from_counts(c):
    """BLEU up to order 4, exponential smoothing and effective order, 0–100."""
    a,b=c['candidate_tokens'],c['reference_tokens']
    if not b: return None
    if not a or not c['match_1']: return 0.
    logs=[]; smooth=1
    for n in range(1,5):
        m,t=c[f'match_{n}'],c[f'total_{n}']
        if not t: break
        if not m:
            smooth*=2; p=1/(smooth*t)
        else: p=m/t
        logs.append(math.log(p))
    return 100*math.exp(min(0,1-b/a)+sum(logs)/len(logs))

# A range may share a currency/scale suffix, e.g. "từ 2 đến 3 triệu đồng".
_NUM=r"(?:\d{1,3}(?:[., ]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?)"
_SCALE=r"(?:tỷ|tỉ|triệu|nghìn|ngàn)"
_CUR=r"(?:đồng|vnd|₫)"
_RANGE=re.compile(rf"(?<!\w)({_NUM})\s*({_SCALE})?\s*(?:{_CUR})?\s*(?:đến|tới|–|—|-)\s*({_NUM})\s*({_SCALE})?\s*{_CUR}(?!\w)")
_SINGLE=re.compile(rf"(?<!\w)({_NUM})\s*({_SCALE})?\s*{_CUR}(?!\w)")
_MULT={'tỷ':10**9,'tỉ':10**9,'triệu':10**6,'nghìn':1000,'ngàn':1000}
def monetary_value(n,scale):
    # Grouped thousands are preferred for 1.000/1,000. One decimal
    # separator is supported only with an explicit scaled currency.
    if re.fullmatch(r"\d{1,3}(?:[., ]\d{3})+",n): n=re.sub(r"[^0-9]","",n)
    elif scale and re.fullmatch(r"\d+[.,]\d+",n): n=n.replace(",",".")
    elif not n.isdigit(): return None
    try: v=Decimal(n)*_MULT.get(scale,1)
    except InvalidOperation: return None
    return int(v) if v==v.to_integral_value() else None

def monetary_keys(text):
    text=norm(text); keys=set()
    for match in _RANGE.finditer(text):
        a,sa,b,sb=match.groups()
        # Propagate shared scale only when neither endpoint has an explicit
        # separate currency; ambiguity such as "2 đồng đến 3 triệu đồng"
        # is handled by the single-value parser.
        first_scale=sa or (sb if not re.search(r"đồng|vnd|₫",match.group(0)[:match.start(3)-match.start()]) else None)
        for n,s in ((a,first_scale),(b,sb)):
            v=monetary_value(n,s)
            if v is not None: keys.add(v)
    for n,s in _SINGLE.findall(text):
        v=monetary_value(n,s)
        if v is not None: keys.add(v)
    return keys

def automatic(answer, ref, basis, reference_citations=None):
    """No reference answer or candidate truncation. No implicit law-name matching."""
    a,b=tokens(answer),tokens(ref)
    counts=bleu_counts(answer,ref)
    c=overlap(cite_keys(answer), cite_keys(ref+'\n'+basis) if reference_citations is None else reference_citations)
    money=overlap(monetary_keys(answer),monetary_keys(ref))
    # Overlap when reference has no items is N/A even if candidate cites extra.
    # Keep predicted counts for audit; absence isn't proof of hallucination.
    out={'rouge_l':rouge_l(answer,ref),'bleu':bleu_from_counts(counts),
         'answer_coverage':sum((Counter(a)&Counter(b)).values())/len(b) if b else None}
    for prefix,stat in [('legal_citation',c),('monetary',money)]:
        out.update({prefix+'_'+k:v for k,v in stat.items()})
    out.update(counts)
    return out

METRICS=('rouge_l','legal_citation_precision','legal_citation_recall','legal_citation_f1',
         'monetary_precision','monetary_recall','monetary_f1','answer_coverage','bleu',
         'bertscore_precision','bertscore_recall','bertscore_f1')
COUNT_FIELDS=('candidate_tokens','reference_tokens',*(f'{k}_{n}' for n in range(1,5) for k in ('match','total')))
EXTRA_FIELDS=tuple(p+'_'+k for p in ('legal_citation','monetary') for k in ('expected_count','predicted_count'))

class BertMetric:
    def __init__(self,config,revision=None,device=None,batch_size=8):
        import torch
        from huggingface_hub import snapshot_download
        from bert_score import BERTScorer
        from transformers import AutoTokenizer
        import importlib.metadata
        repo=config['model']; revision=revision or config['revision']
        # Download a single immutable snapshot and use it for both validation and scoring.
        local=snapshot_download(repo,revision=revision,allow_patterns=['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.txt','added_tokens.json'])
        from pathlib import Path
        self.revision=Path(local).name
        if revision and self.revision!=revision: raise ValueError('BERTScore revision must be full resolved SHA')
        self.tokenizer=AutoTokenizer.from_pretrained(local,use_fast=False)
        self.limit=min(config['max_tokens'],self.tokenizer.model_max_length)
        self.batch_size=batch_size
        device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.scorer=BERTScorer(model_type=local,num_layers=config['num_layers'],batch_size=batch_size,
                               device=device,idf=False,rescale_with_baseline=False,use_fast_tokenizer=False)
        self.info={'repo':repo,'revision':self.revision,'device':device,'batch_size':batch_size,
                   'max_tokens':self.limit,'num_layers':config['num_layers'],'idf':False,'rescale_with_baseline':False,
                   'tokenizer':'slow','versions':{k:importlib.metadata.version(k) for k in ('torch','transformers','bert-score','huggingface-hub')}}
    def score(self,pairs):
        result=[]; good=[]
        for i,(a,b) in enumerate(pairs):
            # Preserve case for contextual embeddings; normalize only Unicode and whitespace.
            import unicodedata
            a,b=[' '.join(unicodedata.normalize('NFC',v).split()) for v in (a,b)]
            if not a or not b:
                result.append({'bertscore_status':'empty_text'}); continue
            if max(len(self.tokenizer.encode(v,add_special_tokens=True,truncation=False)) for v in (a,b))>self.limit:
                result.append({'bertscore_status':'too_long'}); continue
            result.append({'bertscore_status':'ok'}); good.append((i,a,b))
        for start in range(0,len(good),self.batch_size):
            part=good[start:start+self.batch_size]
            p,r,f=self.scorer.score([v[1] for v in part],[v[2] for v in part],batch_size=self.batch_size)
            for (i,_,_),x,y,z in zip(part,p.tolist(),r.tolist(),f.tolist(),strict=True):
                if not all(math.isfinite(v) for v in (x,y,z)): raise ValueError('Non-finite BERTScore')
                result[i].update(bertscore_precision=x,bertscore_recall=y,bertscore_f1=z)
        return result
