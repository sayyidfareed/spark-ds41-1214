"""Compile the ordinary text trial's actual collective decision against four synthetic ranks."""
from pathlib import Path
import subprocess
import tempfile

engine = Path(__file__).resolve().parents[2]
cmd = (engine / "server/cmd.h").read_text()
start = cmd.index("template<class Model, class Ring>\nbool verify_unspill")
vote = '#include "server/durable_cmd.h"\nnamespace durable = srv::durable;\n'
serve = (engine / "server/serve.cpp").read_text()
state = (engine / "model/state.cu").read_text()
integrity = state[state.index("  size_t bad = 0;", state.index("void Model::Impl::state_unspill")):
                  state.index("  ss.kept = false;", state.index("void Model::Impl::state_unspill"))]
image = serve[serve.index("      if (pl.q > 0 && pl.how != kLive"):
              serve.index("      // Prefer RAM when the disk checkpoint")]
predicate = cmd[cmd.index("inline bool local_text_checkpoint_ready"):cmd.index("inline bool text_checkpoint_ready")]
body = vote + predicate + cmd[start:cmd.index("model::Ctl to_ctl", start)]
if "stage_text_checkpoint(m, ring, c);" not in (engine / "server/cmd.cpp").read_text():
    raise RuntimeError("follower command is missing")
ring = r"""
struct Collective {
  std::barrier<> barrier{4};
  std::array<std::array<unsigned char, 256>, 4> input{};
};
struct Ring {
  Collective& all; int rank;
  void allgather_host(const void* mine, void* out, size_t size) {
    assert(size <= all.input[rank].size());
    std::memcpy(all.input[rank].data(), mine, size);
    all.barrier.arrive_and_wait();
    for (size_t i = 0; i < 4; ++i) std::memcpy(static_cast<unsigned char*>(out) + i * size, all.input[i].data(), size);
    all.barrier.arrive_and_wait();
  }
};
"""
program = """
#include <algorithm>
#include <cstdint>
#include <vector>
#include <array>
#include <barrier>
#include <cassert>
#include <cstring>
#include <map>
#include <set>
#include <thread>
""" + ring + """
struct Cmd { int handle, next, pos0; int n=0, rows=-1; };
struct Model {
  struct Info { bool on_disk; int saved; std::vector<int> snaps; int end_pos=-1; };
  using StateInfo = Info;
  int refuse = 0, attempts = 0;
  std::map<int,Info> handles{{7,{true,8192,{8193}}},{11,{false,1024,{1024}}}};
  std::vector<int> state_sessions() {
    std::vector<int> out;
    for (auto& entry : handles) out.push_back(entry.first);
    return out;
  }
  Info state_info(int h) {
    auto it = handles.find(h);
    return it == handles.end() ? Info{false,0,{}} : it->second;
  }
  bool state_stage_spilled_snapshot(int src, int out, int snap) {
    assert(src==7 && snap==8193 && !handles.contains(out));
    ++attempts;
    if (refuse==1) return false;
    handles[out] = {false, refuse==2 ? 4096 : 8192,{snap}};
    return true;
  }
  void state_free(int h) { assert(h==19 || h==7); handles.erase(h); }
};
namespace model { using Model = ::Model; }
""" + body + """
struct Checksums {
  uint64_t sums[2]={42,42};
  uint64_t* sum(size_t off, bool readback) { assert(off==0); return &sums[readback]; }
};
void die(const char*, ...) { throw 1; }
struct Restore : Model {
  void finish(int rank, bool corrupt, bool read_failed, bool kept=false) {
    Checksums disk;
    struct { Checksums* disk; } s{&disk};
    struct { bool kept; } ss{kept};
    int h=7;
    const std::vector<size_t> back=read_failed ? std::vector<size_t>{} : std::vector<size_t>{0};
    if (corrupt) ++disk.sums[1];
""" + integrity + """
    handles.at(h).on_disk=false;
  }
};
enum { kLive, kSnap, kEnd };
struct Plan { int q=0, how=kLive; };
struct TextChoice { int id,p,s; Plan pl; };
struct ImageChoice {
  Restore& model; Ring& ring;
  bool text_alternate_ready(int h, TextChoice choice) {
    Cmd cmd{h,choice.pl.how==kSnap ? 8193 : -1,choice.pl.q,choice.s<0, choice.pl.how==kEnd ? 8192 : -1};
    return durable::vote(ring,local_text_checkpoint_ready(model.state_info(h),cmd));
  }
  int choose(int how) {
    int h=7, src_id=1, p=8192, s=-1;
    int* src=&h;
    Plan pl{8192,how};
""" + image + """
    if (!pl.q) assert(!src && !p && s==-1);
    return pl.q;
  }
};
""" + """
int main() {
  Restore kept;
  bool fatal=false;
  try { kept.finish(0,true,false,true); } catch (int) { fatal=true; }
  assert(fatal);
  for (int mode=0;mode<6;++mode) {
    Collective all;
    std::array<std::thread,4> threads;
    for (int rank=0;rank<4;++rank) threads[rank]=std::thread([&,rank]{
      Ring ring{all,rank}; Restore m;
      // Good, rank-0 checksum, worker checksum, worker read error, absent rank 0, absent worker.
      if ((mode==4 && rank==0) || (mode==5 && rank==3)) m.handles.erase(7);
      else m.finish(rank,(mode==1 && rank==0) || (mode==2 && rank==2),mode==3 && rank==2);
      assert(verify_unspill(m,ring,7)==(mode==0));
      assert(m.handles.contains(7)==(mode==0));
      assert(m.handles.at(11).saved==1024);
    });
    for (auto& thread:threads) thread.join();
  }
  for (int mode=0;mode<8;++mode) {
    Collective all;
    std::array<std::thread,4> threads;
    for (int rank=0;rank<4;++rank) threads[rank]=std::thread([&,rank]{
      Ring ring{all,rank}; Restore m;
      auto& state=m.handles.at(7);
      state.on_disk=false; state.end_pos=8192;
      if (rank==1 && mode==1) state.saved=4096;
      if (rank==2 && mode==2) state.snaps.clear();
      if (rank==3 && mode==3) state.end_pos=-1;
      if ((mode==4 && rank==1) || (mode==5 && rank==0)) state.on_disk=true;
      if ((mode==6 && rank==1) || (mode==7 && rank==0)) m.handles.erase(7);
      ImageChoice image{m,ring};
      assert(image.choose(mode==3 ? kEnd:kSnap)==(mode==0 ? 8192:0));
    });
    for (auto& thread:threads) thread.join();
  }
  for (int mode : {0,1,2,3,4,5}) {
    Collective all;
    std::array<std::thread,4> threads;
    for (int rank=0;rank<4;++rank) threads[rank]=std::thread([&,rank]{
      Ring ring{all,rank}; Model m;
      if (rank==2) {
        if (mode==1 || mode==2) m.refuse=mode;
        if (mode==3) m.handles[19]={false,888,{888}};
        if (mode==4) m.handles[7].snaps.clear();
        if (mode==5) m.handles[7].on_disk=false;
      }
      assert(stage_text_checkpoint(m,ring,Cmd{7,19,8193})==(mode==0));
      assert(m.state_info(11).saved==1024 && m.state_info(7).saved==8192);
      assert(m.attempts==(mode<=2 ? 1 : 0));
      if (!mode) assert(m.state_info(19).saved==8192);
      else if (mode==3 && rank==2) assert(m.state_info(19).saved==888);
      else assert(!m.handles.contains(19));
    });
    for(auto& thread : threads) thread.join();
  }
}
"""
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "vote.cpp"
    path.write_text(program)
    exe = path.with_suffix("")
    subprocess.run(["nice","-n","19","g++","-std=c++20","-O1","-pthread","-Wall","-Wextra","-Werror",
                    "-I",str(engine.resolve()),str(path),"-o",str(exe)],check=True)
    subprocess.run([str(exe)],check=True,timeout=15)
print("Four simulated ranks passed six named unspills, six staged snapshots and eight resident restore votes.")
