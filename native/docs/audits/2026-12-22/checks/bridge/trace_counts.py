import numpy as np
import warp as wp
from src.atoms import accumulate
for device in ("cpu","vulkan-software"):
    vals=wp.array(np.array([1.0, 7.0],dtype=np.float64),device=device)
    for keys in ([-1,-1],[-1,0]):
        data=wp.array(np.array(keys,dtype=np.int32),device=device)
        dest=wp.zeros(1,dtype=wp.float64,device=device)
        prior=wp.zeros(2,dtype=wp.float64,device=device)
        wp.launch(accumulate,2,inputs=[data,vals,dest,prior],device=device)
        wp.synchronize_device(device)
        wp.start_kernel_trace(device)
        before=wp.device_stats(device)
        wp.launch(accumulate,2,inputs=[data,vals,dest,prior],device=device)
        after=wp.device_stats(device)
        rec=wp.stop_kernel_trace()
        print(device,keys,'dispatches',after['dispatches']-before['dispatches'],'trace',[(row['name'],row['completed'],row['launches'],row['execution_path']) for row in rec], 'dest',dest.numpy().tolist())
