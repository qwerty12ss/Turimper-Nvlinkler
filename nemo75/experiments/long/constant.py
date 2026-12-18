"""One cuBLASLt algorithm per projection. Establish shape invariance first."""
from batch.stable import product
original_mm=torch.mm
try:
    torch.mm=product
    print('fixed GEMM order',flush=True)
    projections('shape_constant')
    fixed_equality=run_equivalence('fixed_equality',configs=(0,16),sizes=((3839,4),(4095,4),(2047,4),(1336,4),(3583,73),(3583,512),(3839,1)))
except (AssertionError,RuntimeError) as err:
    import traceback
    traceback.print_exc()
finally:
    torch.mm=original_mm
