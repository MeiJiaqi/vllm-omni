"""Private single-request loopback harness for MiniMax-H3-Image TP2."""
import base64, io, json, os, socket, sys, time, traceback
import multiprocessing as mp
from pathlib import Path
from http.server import HTTPServer,BaseHTTPRequestHandler

def worker(rank, pipe, port, use_default):
    with open(f"{os.environ['RUN']}/rank{rank}.log", "w", buffering=1) as log:
        os.dup2(log.fileno(),1)
        os.dup2(log.fileno(),2)
        try:
            run(rank,pipe,port,use_default)
        except BaseException as exc:
            traceback.print_exc()
            pipe.send((False,repr(exc)))
            raise

def run(rank,pipe,port,use_default):
    if os.environ.get('COMPAT'): import compat
    import torch,torch_npu,vllm,vllm_ascend
    from vllm_omni.diffusion.data import OmniDiffusionConfig,DiffusionParallelConfig
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import get_minimax_h3_image_post_process_func
    print("VERSIONS",torch.__version__,torch_npu.__version__,vllm.__version__,vllm_ascend.__file__)
    parallel = DiffusionParallelConfig(tensor_parallel_size=2, text_encoder_tp_size=2, sequence_parallel_size=1, data_parallel_size=1)
    config=OmniDiffusionConfig.from_kwargs(
        model=os.environ['MODEL'], num_gpus=2,parallel_config=parallel, master_port=port,
        dtype=torch.bfloat16, enforce_eager=True,
        cache_config={} if use_default else {"minimax_h3_adaln_cache":False,"minimax_h3_adaln_offload":False},
        diffusion_offload_config={"mode":"layer","components":["text_encoder"],
            "layer_options":{"text_encoder":{"weight_transfer":"rank-local"}}},
        additional_config={"minimax_h3_batch_adaln": not use_default,"npu_deterministic":True})
    config.master_port=port
    config.enrich_config()
    print("CONFIG",config.model_class_name,config.cache_config,config.parallel_config,config.diffusion_offload_config)
    w=DiffusionWorker(rank,rank,config,set_proc_title=False)
    p=w.model_runner.pipeline
    dit=p.transformer
    print("LOADED",rank,torch.npu.get_device_name(rank),type(p).__name__,type(dit).__name__,p._batch_adaln,
          dit.adaln_cache.max_bytes,dit.adaln_cache.offload_weights,dit.training,torch.npu.memory_allocated()/2**30)
    assert len(dit.blocks)==50
    if not use_default:
        assert p._batch_adaln and not dit.adaln_cache.max_bytes and not dit.adaln_cache.offload_weights
    post=get_minimax_h3_image_post_process_func(config)
    # No PyTorch hooks: the candidate explicitly falls back when a module has hooks.
    cls=type(dit.blocks[0].adaln_proj)
    old=cls.forward
    ids={id(b.adaln_proj) for b in dit.blocks}
    calls=[]
    def counted(mod, t_emb):
        if id(mod) in ids: calls.append(t_emb.shape[0])
        return old(mod,t_emb)
    cls.forward=counted
    torch.npu.synchronize()
    pipe.send((True,"ready"))
    while True:
        job=pipe.recv()
        if job is None: break
        reqid=job['id']
        p._batch_adaln=job["mode"]=="B"
        assert (job["mode"]=="C")==use_default
        print("START",time.time(),reqid,job['size'])
        params=OmniDiffusionSamplingParams(seed=job['seed'], width=job['size'], height=job['size'],
            num_inference_steps=6, generator_device="cpu",output_type="pil")
        req=OmniDiffusionRequest(prompt=job['prompt'],sampling_params=params,request_id=reqid)
        calls.clear()
        torch.npu.reset_peak_memory_stats()
        start=time.perf_counter()
        out=w.execute_model(req,config)
        torch.npu.synchronize()
        dt=time.perf_counter()-start
        if not use_default:
            expected=[6]*50 if p._batch_adaln else [1]*300
            if calls!=expected:
                raise RuntimeError(f"incorrect projection count {len(calls)}, {calls[:10]}, training={dit.training}, hooks={dit.adaln_cache._has_forward_hooks(dit)}")
        data=dict(rank=rank,model_s=dt,calls=len(calls),rows=sum(calls),peak_alloc_GiB=torch.npu.max_memory_allocated()/2**30,peak_reserved_GiB=torch.npu.max_memory_reserved()/2**30)
        print("DONE",reqid,data)
        payload=b''
        if rank==0:
            t_post=time.perf_counter()
            im=post(out.output,sampling_params=params)[0]
            assert im.size==(job['size'],)*2 and im.mode=='RGB'
            t_png=time.perf_counter()
            data["post_s"]=t_png-t_post
            buf=io.BytesIO()
            im.save(buf,format="PNG",compress_level=1)
            payload=buf.getvalue()
            data["png_s"]=time.perf_counter()-t_png
        del out
        pipe.send((True,data))
        if rank==0:pipe.send_bytes(payload)
    w.shutdown()

class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        job=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if self.path=="/stop":
            self.server.running=False
            self.send_response(200);self.end_headers()
            return
        try:
            for ch in self.server.channels: ch.send(job)
            ranks=[]
            for i,ch in enumerate(self.server.channels):
                ok,meta=ch.recv()
                if not ok: raise RuntimeError(meta)
                ranks.append(meta)
                if i==0: png=ch.recv_bytes()
            t_encode=time.perf_counter()
            encoded=base64.b64encode(png).decode()
            body=json.dumps({"ranks":ranks,"base64_s":time.perf_counter()-t_encode,"b64_json":encoded}).encode()
            self.send_response(200)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except Exception as exc:
            self.server.running=False
            self.send_error(500,str(exc))
            traceback.print_exc()
if __name__=='__main__':
    mp.set_start_method("spawn")
    with socket.socket() as s:
        s.bind(('127.0.0.1',0)); port=s.getsockname()[1]
    http=HTTPServer(('127.0.0.1',0),Handler)
    http.timeout=2
    http.running=True
    http.channels=[]
    workers=[]
    try:
        for rank in range(2):
            conn,child=mp.Pipe()
            proc=mp.Process(target=worker,args=(rank,child,port,"default" in sys.argv))
            proc.start()
            child.close()
            workers.append(proc)
            http.channels.append(conn)
        for ch in http.channels:
            while not ch.poll(2):
                assert all(p.is_alive() for p in workers)
            ok,info=ch.recv()
            assert ok, info
        print("READY",http.server_port)
        Path(os.environ['RUN'],"port").write_text(str(http.server_port))
        idle=time.time()
        while http.running and all(p.is_alive() for p in workers):
            http.handle_request()
            if time.time()-idle>7200: break
    finally:
        http.server_close()
        for ch in http.channels:
            try:ch.send(None)
            except Exception:pass
        for p in workers:
            p.join(8)
            if p.is_alive():p.terminate()
