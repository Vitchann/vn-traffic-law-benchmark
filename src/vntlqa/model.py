"""HF adapters. Dependencies installed in separate Colab environments."""
import time, re, hashlib
class ContextOverflow(ValueError): pass
class IncompleteOutput(ValueError): pass

def revision_of(spec):
    from huggingface_hub import HfApi
    return HfApi().model_info(spec['id'],revision=spec.get('revision','main')).sha

class Model:
    def __init__(self,spec,cfg,revision):
        import torch, transformers as tr
        if not torch.cuda.is_available(): raise RuntimeError('Select GPU runtime in Colab')
        self.torch=torch; self.spec=spec; self.cfg=cfg; self.kind=spec['adapter']
        dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        kwargs=dict(revision=revision,device_map='auto',trust_remote_code=spec.get('trust_remote_code',False))
        if self.kind=='harmony':
            kwargs['torch_dtype']='auto'
        else:
            kwargs['torch_dtype']=dtype
            kwargs['attn_implementation']=cfg.get('attention','eager')
            if cfg['quantization']=='nf4':
                kwargs['quantization_config']=tr.BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype)
            elif cfg['quantization']!='none': raise ValueError('Unknown quantization')
        if self.kind in ('gemma3','gemma4'):
            self.processor=tr.AutoProcessor.from_pretrained(spec['id'],revision=revision)
            cls=tr.AutoModelForMultimodalLM if self.kind=='gemma4' else tr.AutoModelForImageTextToText
            self.model=cls.from_pretrained(spec['id'],**kwargs)
            self.tokenizer=self.processor.tokenizer
        else:
            self.tokenizer=tr.AutoTokenizer.from_pretrained(spec['id'],revision=revision,trust_remote_code=spec.get('trust_remote_code',False))
            if self.kind=='pho': kwargs.pop('attn_implementation',None); kwargs['config']=tr.AutoConfig.from_pretrained(spec['id'],revision=revision,trust_remote_code=True); kwargs['config'].attn_config['attn_impl']='torch'
            self.model=tr.AutoModelForCausalLM.from_pretrained(spec['id'],**kwargs)
        self.model.eval()
        self.device=self.model.get_input_embeddings().weight.device
        self.dtype=str(dtype) if self.kind!='harmony' else 'native_MXFP4'
    def generate(self, prompt, seed):
        torch=self.torch; tr=__import__('transformers')
        tr.set_seed(seed)
        kwargs=dict(add_generation_prompt=True,tokenize=True,return_tensors='pt',return_dict=True)
        messages=[{'role':'user','content':prompt}]
        if self.kind=='qwen3': kwargs['enable_thinking']=self.cfg.get('reasoning',False)
        if self.kind=='harmony': kwargs['reasoning_effort']=self.cfg.get('reasoning_effort','low')
        if self.kind in ('gemma3','gemma4'):
            messages=[{'role':'user','content':[{'type':'text','text':prompt}]}]
            if self.kind=='gemma4': kwargs['enable_thinking']=False
            inputs=self.processor.apply_chat_template(messages,**kwargs)
        else:
            inputs=self.tokenizer.apply_chat_template(messages,**kwargs)
        if not hasattr(inputs,'keys'): inputs={'input_ids':inputs,'attention_mask':torch.ones_like(inputs)}
        inputs={k:v.to(self.device) for k,v in inputs.items()}
        n=inputs['input_ids'].shape[-1]
        limit=self.cfg['max_new_tokens']
        if n+limit>self.spec['context']: raise ContextOverflow(f'{n}+{limit}>{self.spec["context"]}')
        options={'max_new_tokens':limit,'do_sample':self.cfg['do_sample'],'use_cache':True}
        if self.cfg['do_sample']:
            options.update({k:self.cfg[k] for k in ('temperature','top_p','top_k')})
        else: options.update(temperature=None,top_p=None,top_k=None)
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            options['pad_token_id']=self.tokenizer.eos_token_id
        torch.cuda.synchronize(); start=time.perf_counter()
        with torch.inference_mode(): out=self.model.generate(**inputs,**options)
        torch.cuda.synchronize(); secs=time.perf_counter()-start
        ids=out[0,n:].tolist(); raw=self.tokenizer.decode(ids,skip_special_tokens=False)
        response=self.tokenizer.decode(ids,skip_special_tokens=True).strip()
        if self.kind=='harmony':
            from openai_harmony import load_harmony_encoding,HarmonyEncodingName,Role
            enc=load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
            # Generation may omit terminal <|return|>; Harmony parser accepts incomplete final.
            segments=enc.parse_messages_from_completion_tokens(ids,Role.ASSISTANT,strict=False)
            response='\n'.join(c.text for m in segments if m.channel=='final' for c in m.content if hasattr(c,'text')).strip()
            if not response: raise IncompleteOutput('Harmony final channel missing')
        elif self.kind=='r1' or (self.kind=='qwen3' and self.cfg.get('reasoning')):
            # Templates may open <think> before generated suffix.
            if '</think>' not in raw: raise IncompleteOutput('No completed reasoning separator')
            response=raw.split('</think>',1)[1]
            for tok in self.tokenizer.all_special_tokens: response=response.replace(tok,'')
            response=response.strip()
        elif '<think>' in response:
            if '</think>' not in response: raise IncompleteOutput('Unclosed reasoning')
            response=re.sub(r'<think>.*?</think>','',response,flags=re.S).strip()
        if not response: raise IncompleteOutput('Empty final')
        return {'answer':response,'input_tokens':n,'output_tokens':len(ids),'seconds':round(secs,4),'finish_reason':'length' if len(ids)>=limit else 'stopped'}
