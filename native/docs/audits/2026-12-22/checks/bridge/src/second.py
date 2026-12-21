import warp as wp
@wp.struct
class Plane:
    data: wp.array3d(dtype=int)

@wp.struct
class Mesh:
    left: Plane
    right: Plane

@wp.kernel
def rotate3(x:Mesh, y:wp.array3d(dtype=int),bias:int):
    d,r,c=wp.tid()
    col=(c+1)%y.shape[2]+bias
    y[d,r,col]=x.right.data[d,r,c]+10000*d+100*r+c
