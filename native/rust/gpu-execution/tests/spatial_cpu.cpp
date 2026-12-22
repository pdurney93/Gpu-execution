// SPDX-License-Identifier: AGPL-3.0-only
// Compile together with warp_spatial.cpp using -std=c++17 -Iwarp-native.
#include <cassert>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>
extern "C" {
uint64_t gx_grid(const int*, const float*, int, float);
uint64_t gx_mesh(const float*, int, const int*, int);
void gx_release(uint64_t);
bool gx_enter();
void gx_leave();
int gx_query(int, uint64_t, const float*, double*);
}

void exercise() {
    int dims[] = {8, 4, 2};
    float p[] = {0,0,0, .25f,0,0, 2,0,0};
    float args[18] = {0,0,0, .5f};
    double result[9]{};
    assert(!gx_grid(dims,p,3,0));
    assert(gx_enter());
    auto grid = gx_grid(dims,p,3,1);
    assert(grid && gx_query(2,grid,args,result)==0);
    uint64_t cursor = result[0];
    assert(gx_query(7,cursor,args,result)==8);
    assert(gx_query(3,cursor,args,result)==0 && result[0]==0);
    assert(gx_enter());
    assert(gx_query(3,cursor,args,result)==8);
    gx_leave();
    gx_release(grid);
    assert(gx_query(1,grid,args,result)==8);
    assert(gx_query(3,cursor,args,result)==0 && result[0]==1);
    assert(gx_query(3,cursor,args,result)==0 && result[0]==-1);
    gx_leave();
    assert(gx_enter());
    assert(gx_query(3,cursor,args,result)==8);
    auto empty = gx_grid(dims,p,0,1);
    assert(empty && gx_query(2,empty,args,result)==0);
    assert(gx_query(3,result[0],args,result)==0 && result[0]==-1);
    gx_release(empty);
    float xyz[] = {0,0,0, 1,0,0, 0,1,0};
    int bad[] = {0,1,3};
    assert(!gx_mesh(xyz,3,bad,1));
    int indices[] = {0,1,2};
    auto mesh = gx_mesh(xyz,3,indices,1);
    float bary[] = {0,.25f,.5f};
    assert(mesh && gx_query(0,mesh,bary,result)==0 && result[0]==.5 && result[1]==.25);
    float ray[] = {.2f,.3f,2,0,0,-1,10};
    assert(gx_query(5,mesh,ray,result)==0 && result[0]==1 && result[3]==2);
    float point[] = {.2f,.3f,1,10};
    assert(gx_query(4,mesh,point,result)==0 && result[0]==1 && result[2]==0);
    float box[] = {-1,-1,-1,2,2,2};
    assert(gx_query(6,mesh,box,result)==0);
    auto faces = uint64_t(result[0]);
    assert(gx_query(7,faces,box,result)==0 && result[0]==0);
    assert(gx_query(7,faces,box,result)==0 && result[0]==-1);
    gx_release(mesh);
    std::vector<int> many;
    for (int i=0; i<73; ++i) many.insert(many.end(), {0,1,2});
    mesh = gx_mesh(xyz,3,many.data(),73);
    assert(mesh && gx_query(6,mesh,box,result)==0);
    faces = uint64_t(result[0]);
    std::vector<bool> seen(73);
    for (int i=0; i<73; ++i) {
        assert(gx_query(7,faces,box,result)==0);
        int face = int(result[0]);
        assert(face >= 0 && face < 73 && !seen[face]);
        seen[face] = true;
    }
    assert(gx_query(7,faces,box,result)==0 && result[0]==-1);
    gx_release(mesh);
    gx_leave();
}
int main() {
    for (int i=0; i<32; ++i) exercise();
    std::thread worker(exercise);
    exercise();
    worker.join();
}
