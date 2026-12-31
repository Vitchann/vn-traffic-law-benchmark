"""Các adapter sinh văn bản. Chỉ tải model, không gọi dịch vụ inference."""
import time, re, os, hashlib
from pathlib import Path

class ContextOverflow(ValueError): pass
class IncompleteOutput(ValueError):
    def __init__(self,message,record=None):
        super().__init__(message); self.record=record or {}

def auth(spec):
    # Secret được notebook đọc vào biến môi trường, không lưu ra manifest/file.
    return os.environ.get(spec.get('hf_secret','HF_TOKEN')) or os.environ.get('HF_TOKEN') or False

def revision_of(spec):
    from huggingface_hub import HfApi, hf_hub_download
    token=auth(spec)
    if spec.get('token_required') and not token:
        raise RuntimeError(f"Thêm Secret {spec['hf_secret']} (hoặc HF_TOKEN), chấp nhận quyền trên https://huggingface.co/{spec['id']}")
    info=HfApi().model_info(spec['id'],revision=spec.get('revision','main'),token=token)
    files={x.rfilename for x in (info.siblings or [])}
    if spec['adapter']=='gguf_vistral':
        if spec['gguf_file'] not in files: raise RuntimeError('Không tìm thấy GGUF đã đăng ký.')
    else:
        if 'config.json' not in files or not any(
            name.endswith('.safetensors') and not name.startswith('adapter_') or
            re.fullmatch(r'pytorch_model(?:-\d+-of-\d+)?\.bin',name) for name in files):
            raise RuntimeError(f"{spec['id']}: không thấy checkpoint đầy đủ (config + weights). Không tự thay bằng base/adapter chưa xác minh.")
    if not info.sha: raise RuntimeError('Không resolve được commit HF.')
    if spec['adapter']!='gguf_vistral':
        hf_hub_download(spec['id'],'config.json',revision=info.sha,token=token)
    return info.sha

def completion_prompt(kind,prompt):
    if kind=='pho': return '### Câu hỏi: '+prompt+'\n### Trả lời:'
    if kind=='lawvina': return '### Hướng dẫn: Trả lời câu hỏi theo yêu cầu dưới đây.\n### Câu hỏi: '+prompt+'\n### Trả lời:'
    if kind=='qa_completion': return 'Hỏi: '+prompt+'\nĐáp: '
    if kind=='base_completion': return prompt+'\n\nTrả lời: '
    if kind=='gguf_vistral': return '<<SYS>>\nBạn là trợ lý trả lời bằng tiếng Việt.\n<</SYS>>\n## user:\n'+prompt+'\n## assistant:\n'
    raise ValueError(f'No completion template for {kind}')

class Model:
    def __init__(self,spec,cfg,revision):
        import torch
        if not torch.cuda.is_available(): raise RuntimeError('Select GPU runtime in Colab')
        self.torch=torch; self.spec=spec; self.cfg=cfg; self.kind=spec['adapter']
        self.context=spec['context']
        if self.kind=='gguf_vistral':
            self._init_gguf(revision); return
        import transformers as tr
        dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        common=dict(revision=revision,token=auth(spec),trust_remote_code=spec.get('trust_remote_code',False))
        kwargs=dict(common,device_map={'':0})
        if self.kind=='harmony':
            kwargs['torch_dtype']='auto'
        else:
            kwargs['torch_dtype']=dtype
            kwargs['attn_implementation']=cfg.get('attention','eager')
            if cfg['quantization']=='nf4':
                kwargs['quantization_config']=tr.BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype)
            elif cfg['quantization']!='none': raise ValueError('Unknown quantization')
        if self.kind in ('gemma3','gemma4'):
            self.processor=tr.AutoProcessor.from_pretrained(spec['id'],**common)
            cls=tr.AutoModelForMultimodalLM if self.kind=='gemma4' else tr.AutoModelForImageTextToText
            self.model=cls.from_pretrained(spec['id'],**kwargs)
            self.tokenizer=self.processor.tokenizer
        else:
            self.tokenizer=tr.AutoTokenizer.from_pretrained(spec['id'],**common)
            if self.kind=='pho':
                # PhoGPT custom MPT remote code; dùng cách tải không quant từ tác giả.
                kwargs.pop('attn_implementation',None); kwargs.pop('device_map',None)
                conf=tr.AutoConfig.from_pretrained(spec['id'],**common)
                conf.attn_config['attn_impl']='torch'; conf.init_device='cuda'; kwargs['config']=conf
            self.model=tr.AutoModelForCausalLM.from_pretrained(spec['id'],**kwargs)
        self.model.eval()
        self.device=self.model.get_input_embeddings().weight.device
        if self.device.type!='cuda': raise RuntimeError('Model không nằm trên GPU.')
        model_context=getattr(self.model.config,'max_position_embeddings',None)
        if isinstance(model_context,int) and model_context>0: self.context=min(self.context,model_context)
        self.dtype=str(dtype) if self.kind!='harmony' else 'native_MXFP4'

    def _init_gguf(self,revision):
        from huggingface_hub import hf_hub_download
        import llama_cpp
        if not llama_cpp.llama_supports_gpu_offload():
            raise RuntimeError('llama-cpp-python chưa có CUDA; cài lại theo cell setup (không chạy CPU ngầm).')
        p=hf_hub_download(self.spec['id'],self.spec['gguf_file'],revision=revision,token=auth(self.spec))
        # File GGUF được xác minh ở model card; tránh nhầm quant/revision.
        h=hashlib.sha256()
        with open(p,'rb') as f:
            for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
        if h.hexdigest()!=self.spec['gguf_sha256']: raise RuntimeError('GGUF hash mismatch')
        self.model=llama_cpp.Llama(model_path=p,n_ctx=self.context,n_gpu_layers=-1,n_batch=256,verbose=False)
        self.dtype=self.spec['quantization']

    def _generate_gguf(self,prompt,seed):
        text=completion_prompt(self.kind,prompt)
        ids=self.model.tokenize(text.encode('utf-8'),add_bos=True,special=True)
        n=len(ids); limit=self.cfg['max_new_tokens']
        if n+limit>self.context: raise ContextOverflow(f'{n}+{limit}>{self.context}')
        start=time.perf_counter()
        result=self.model.create_completion(prompt=ids,max_tokens=limit,seed=seed,
            temperature=self.cfg['temperature'] if self.cfg['do_sample'] else 0.0,
            top_p=self.cfg['top_p'],top_k=self.cfg['top_k'],
            repeat_penalty=1.0,stop=['\n## user:'],echo=False)
        choice=result['choices'][0]; raw=choice['text']
        row={'raw_answer':raw,'input_tokens':result['usage']['prompt_tokens'],
             'output_tokens':result['usage']['completion_tokens'],'seconds':round(time.perf_counter()-start,4),
             'finish_reason':'length' if choice['finish_reason']=='length' else 'stopped'}
        if not raw.strip(): raise IncompleteOutput('Empty final',row)
        return dict(row,answer=raw.strip())

    def generate(self,prompt,seed):
        if self.kind=='gguf_vistral': return self._generate_gguf(prompt,seed)
        torch=self.torch; tr=__import__('transformers')
        tr.set_seed(seed)
        kwargs=dict(add_generation_prompt=True,tokenize=True,return_tensors='pt',return_dict=True)
        messages=[{'role':'user','content':prompt}]
        if self.kind=='vistral': messages.insert(0,{'role':'system','content':'Bạn là trợ lý trả lời bằng tiếng Việt.'})
        if self.kind=='qwen3': kwargs['enable_thinking']=self.cfg.get('reasoning',False)
        if self.kind=='harmony': kwargs['reasoning_effort']=self.cfg.get('reasoning_effort','low')
        if self.kind in ('gemma3','gemma4'):
            messages=[{'role':'user','content':[{'type':'text','text':prompt}]}]
            if self.kind=='gemma4': kwargs['enable_thinking']=False
            inputs=self.processor.apply_chat_template(messages,**kwargs)
        elif self.kind in ('pho','base_completion','qa_completion','lawvina'):
            inputs=self.tokenizer(completion_prompt(self.kind,prompt),return_tensors='pt')
        else:
            inputs=self.tokenizer.apply_chat_template(messages,**kwargs)
        if not hasattr(inputs,'keys'): inputs={'input_ids':inputs,'attention_mask':torch.ones_like(inputs)}
        inputs={k:v.to(self.device) for k,v in inputs.items()}
        n=inputs['input_ids'].shape[-1]; limit=self.cfg['max_new_tokens']
        if n+limit>self.context: raise ContextOverflow(f'{n}+{limit}>{self.context}')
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
        row={'raw_answer':raw,'input_tokens':n,'output_tokens':len(ids),'seconds':round(secs,4),
             'finish_reason':'length' if len(ids)>=limit else 'stopped'}
        response=self.tokenizer.decode(ids,skip_special_tokens=True).strip()
        if self.kind=='harmony':
            from openai_harmony import load_harmony_encoding,HarmonyEncodingName,Role
            enc=load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
            segments=enc.parse_messages_from_completion_tokens(ids,Role.ASSISTANT,strict=False)
            response='\n'.join(c.text for m in segments if m.channel=='final' for c in m.content if hasattr(c,'text')).strip()
            if not response: raise IncompleteOutput('Harmony final channel missing',row)
        elif self.kind=='r1' or (self.kind=='qwen3' and self.cfg.get('reasoning')):
            if '</think>' not in raw: raise IncompleteOutput('No completed reasoning separator',row)
            response=raw.split('</think>',1)[1]
            for tok in self.tokenizer.all_special_tokens: response=response.replace(tok,'')
            response=response.strip()
        elif '<think>' in response:
            if '</think>' not in response: raise IncompleteOutput('Unclosed reasoning',row)
            response=re.sub(r'<think>.*?</think>','',response,flags=re.S).strip()
        if not response: raise IncompleteOutput('Empty final',row)
        return dict(row,answer=response)
