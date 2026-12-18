"""Find changes of GEMM arithmetic with prefill suffix length."""
def projections(tag='shape_check'):
    torch.manual_seed(1201)
    report=[]
    for k,out in [(3072,18528),(3072,4608),(1536,3072),(4096,3072),(3072,4096),(3072,12288),(12288,3072),(3072,512),(3072,768),(768,3072),(3072,132)]:
        w=torch.randn((out,k),device=0,dtype=torch.half)*.018
        x=torch.randn((4096,k),device=0,dtype=torch.half)
        row=[]
        for dtype in [torch.float32,torch.half] if out==512 else [torch.float32]:
            ref=torch.mm(x,w.T,out_dtype=dtype) if dtype==torch.float32 else torch.mm(x,w.T)
            for n in (1,2,3,4,8,16,24,32,63,64,96,128,192,256,320,512,768,1024,1336,1536,2048,3072,3583,3587,3840,4095):
                y=torch.mm(x[:n],w.T,out_dtype=dtype) if dtype==torch.float32 else torch.mm(x[:n],w.T)
                delta=(ref[:n]-y).abs()
                row.append(dict(k=k,out=out,n=n,type=str(dtype),mismatches=int((delta!=0).sum()),maximum=float(delta.max())))
                del y,delta
            print('shape',k,out,dtype,[r['n'] for r in row if r['type']==str(dtype) and r['mismatches']],flush=True)
            del ref
        del w,x
        report.extend(row)
        (here/'experiments/long'/(tag+'.json')).write_text(json.dumps(report,indent=2))
    torch.cuda.empty_cache()

projections()
prior_backend=torch.backends.cuda.preferred_blas_library()
torch.backends.cuda.preferred_blas_library('cublaslt')
cuda_mm=torch.backends.cuda.matmul
previous=(cuda_mm.allow_fp16_reduced_precision_reduction,cuda_mm.allow_fp16_reduced_precision_reduction_split_k)
try:
    cuda_mm.allow_fp16_reduced_precision_reduction=(False,False)
    print("GEMM split-k disabled",flush=True)
    projections('shape_stable')
finally:
    cuda_mm.allow_fp16_reduced_precision_reduction=previous
    torch.backends.cuda.preferred_blas_library(prior_backend)
