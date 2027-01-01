"""Reference overlap is diagnostic only, and not legal correctness."""
import re, unicodedata, json
from .data import digest
def norm(s): return ' '.join(unicodedata.normalize('NFC',s).casefold().split())
def tokens(s): return re.findall(r'[\w]+',norm(s))
def rouge_l(a,b):
    a,b=tokens(a),tokens(b)
    if not a or not b: return None
    # Avoid quadratic cost on abnormally long texts; no hidden truncation.
    if len(a)*len(b)>10_000_000: return None
    dp=[0]*(len(b)+1)
    for x in a:
        prev=0
        for j,y in enumerate(b,1):
            old=dp[j]; dp[j]=prev+1 if x==y else max(dp[j],dp[j-1]); prev=old
    return 2*dp[-1]/(len(a)+len(b))
DOC=re.compile(r'\b\d{1,5}/\d{4}/[A-ZĐ0-9-]+\b',re.I)
ART=re.compile(r'\bđiều\s+(\d+[a-zđ]?)\b',re.I)
def cite_keys(s):
    # High precision heuristic: same sentence or line has exactly one numbered document.
    # No guesses based on bare article numbers / shortened act names.
    keys=set()
    for seg in re.split(r'[;\n]|(?<=[.!?])\s+(?=[A-ZĐÀ-Ỹ])',s):
        docs=set(x.upper() for x in DOC.findall(seg))
        if len(docs)!=1: continue
        doc=next(iter(docs))
        for a in ART.findall(seg): keys.add((doc,a.lower()))
    return keys
def range_keys(s):
    values=set()
    # Explicit VND amounts only, not all numbers in legal text.
    for x in re.findall(r'(?<!\w)(\d{1,3}(?:[., ]\d{3})+|\d+)\s*(?:đồng|vnd|₫)(?!\w)',norm(s)):
        values.add(int(re.sub(r'[^0-9]','',x)))
    return values
def overlap(a,b):
    if not b: return {'precision':None,'recall':None,'f1':None,'expected_count':0,'predicted_count':len(a)}
    p=len(a&b)/len(a) if a else 0.; r=len(a&b)/len(b)
    return {'precision':p,'recall':r,'f1':2*p*r/(p+r) if p+r else 0.,'expected_count':len(b),'predicted_count':len(a)}
def signals(answer,ref,basis):
    return {'rouge_l':rouge_l(answer,ref),'explicit_document_article':overlap(cite_keys(answer),cite_keys(ref+'\n'+basis)),'explicit_vnd_amounts':overlap(range_keys(answer),range_keys(ref))}
def score_max_for(version):
    if version=='1.0': return 2
    if version=='2.0': return 4
    raise ValueError(f'Unknown rubric version {version}')

def judge_json(answer,quality,rubric_version='2.0'):
    score_max=score_max_for(rubric_version)
    text=answer.strip()
    if text.startswith('```') and text.endswith('```'):
        text=re.sub(r'^\x60{3}(?:json)?\s*|\s*\x60{3}$','',text,flags=re.I)
    obj=json.loads(text)
    fields={'K','P','C','R','temporal_status','hallucination','reason'}
    if not isinstance(obj,dict) or set(obj)!=fields: raise ValueError('Unexpected rubric fields')
    for k in ('K','P','C','R'):
        x=obj[k]
        if x is not None and (type(x)!=int or not 0<=x<=score_max): raise ValueError('Invalid score')
    if obj['temporal_status'] not in ('not_assessed','aligned_reference','valid_alternative','wrong_version','unsupported','underdetermined'): raise ValueError('Invalid temporal_status')
    if obj['hallucination'] not in ('verified_contradiction','no_verified_contradiction','undetermined'): raise ValueError('Invalid hallucination')
    if not isinstance(obj['reason'],str) or not obj['reason'].strip(): raise ValueError('Missing reason')
    if quality=='silver' and (obj['P'] is not None or obj['temporal_status']!='not_assessed' or obj['hallucination']!='undetermined'): raise ValueError('Silver cannot verify time or hallucination')
    if quality=='gold' and (obj['temporal_status']=='not_assessed' or (rubric_version=='2.0' and obj['temporal_status']=='underdetermined')) and obj['P'] is not None: raise ValueError('Temporal score with not_assessed')
    return obj
