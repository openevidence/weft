// Infer gene-sized blocks on the physical insert graph before growing any
// transcript. The frame contrast uses no gene catalog and no orientation tags.
#pragma once
#include "weft_pe_graph.hpp"

namespace wpe::flow {

struct Domain { int a,b; double evidence; int strand=0; };
static inline bool stop(char a, char b, char c) {
    return a=='T' && ((b=='A' && (c=='A'||c=='G')) || (b=='G' && c=='A'));
}

// Condition on the number of possible stops in all six reading frames. Under
// exchangeability, the probability that none occupies this frame is exactly
// C(n-m,t) / C(n,t). This contrast is descriptive: overlapping triplets are
// dependent. The position charge covers every start, length and orientation.
static inline double contrast(int m, int t) {
    const int64_t n = 2LL*(3LL*m-2);
    double answer = 0;
    for (int i=0; i<t; ++i) answer -= std::log1p(-(double)m/(double)(n-i));
    return answer;
}
static inline vector<Domain> independent(vector<Domain>& intervals) {
    std::sort(intervals.begin(), intervals.end(), [](const auto& x, const auto& y) {
        return std::tie(x.b, x.a, x.evidence) < std::tie(y.b, y.a, y.evidence);
    });
    vector<double> total(intervals.size()+1);
    vector<size_t> take(intervals.size(), SIZE_MAX);
    for (size_t i=0; i<intervals.size(); ++i) {
        const auto& x = intervals[i];
        auto it = std::upper_bound(intervals.begin(), intervals.begin()+(ptrdiff_t)i,x.a,
            [](int a,const Domain& b){return a < b.b;});
        size_t j = (size_t)(it-intervals.begin());
        total[i+1] = total[i];
        if (total[j]+x.evidence > total[i]) {total[i+1] = total[j]+x.evidence;take[i]=j;}
    }
    vector<Domain> result;
    for (size_t i=take.size();i;) {
        --i;
        if (take[i]!=SIZE_MAX) {result.push_back(intervals[i]);i=take[i];}
    }
    std::reverse(result.begin(),result.end());
    return result;
}
static inline vector<Domain> domains(const string& s) {
    if (s.size() > INT_MAX-3) throw std::overflow_error("physical trail length");
    const int n = (int)s.size(), m=n/3;
    const double address = std::log1p((double)m*(2.0*(n+1.0)-3.0*(m+1.0)));
    if (!m) return {};
    const string r = revcomp(s);
    vector<int> stops((size_t)n-1);
    for (int i=0;i<=n-3;++i) {
        const int j = n-i-3;
        stops[i+1] = stops[i]+(int)stop(s[i],s[i+1],s[i+2])+(int)stop(r[j],r[j+1],r[j+2]);
    }
    vector<Domain> candidate;
    for (int strand : {0,1}) {
        const string& q = strand ? r : s;
        for (int f=0;f<3;++f) {
            int start=f;
            for (int i=f;;i+=3) {
                if (i<=n-3 && q[i]!='N' && q[i+1]!='N' && q[i+2]!='N' && !stop(q[i],q[i+1],q[i+2])) continue;
                if (start<i) {
                    const int a = strand?n-i:start, b = strand?n-start:i;
                    const int t=stops[b-2]-stops[a];
                    double gain=contrast((i-start)/3,t)-address;
                    if (gain>0) candidate.push_back({a,b,gain,strand});
                }
                if (i>n-3) break;
                start=i+3;
            }
        }
    }
    return independent(candidate);
}

static inline u64 edge_key(u32 x, u32 y) { return ((u64)x<<32)|y; }
struct Boundaries { vector<int> cuts; };
struct Partition {
    vector<Boundaries> parts;
    std::unordered_map<u64,bool> blocked;
    vector<u32> first;
    size_t cuts=0;
    void index(const Graph& g) {
        cuts=0;
        first.assign(g.n()+1,0);
        for (size_t i=0;i<g.n();++i) {
            auto& v=parts[i].cuts;
            std::sort(v.begin(),v.end());
            v.erase(std::unique(v.begin(),v.end()),v.end());
            cuts+=v.size();
            if (cuts+g.n()>UINT32_MAX/2) throw std::overflow_error("physical partitions exceed 32 bits");
            first[i+1]=(u32)(i+1+cuts);
        }
    }
    u32 entry(u32 o) const {
        const u32 i = o >> 1;
        return (o & 1u) ? (first[i+1]-1) * 2 + 1 : first[i]*2;
    }

    Graph split(const Graph& g) const {
        Graph h;
        h.stranded = g.stranded;
        h.S.reserve(first.back(), g.S.off.back() + cuts * (K-1));
        h.cov.reserve(first.back());
        h.dead.assign(first.back(), 0);
        h.nx.resize(2*first.back());
        for (u32 i = 0; i < g.n(); ++i) {
            const auto& p = parts[i];
            const string s = g.seq(2*i);
            int a = 0;
            for (size_t k = 0; k <= p.cuts.size(); ++k) {
                int b = k == p.cuts.size() ? g.nk(2*i) : p.cuts[k];
                h.S.push_back(s.substr((size_t)a, (size_t)(b-a+K-1)));
                h.cov.push_back(g.cov[i]);
                a = b;
            }
        }
        for (u32 x = 0; x < g.nx.size(); ++x) for (u32 y : g.nx[x]) {
            if (blocked.count(edge_key(x,y))) continue;
            const u32 u = entry(x^1u)^1u, v = entry(y);
            h.nx[u].push_back(v);
            auto it = g.gap.find(((u64)x << 32) | y);
            if (it != g.gap.end()) h.gap[((u64)u << 32) | v] = it->second;
        }
        return h;
    }

    // Coordinates and membership are in the orientation of each visit, not
    // the canonical strand of the stored unitig. New breakpoints censor an
    // observation on either side: they are not observed molecular ends.
    void project(const Graph& g, const Graph& h, const Frag& f, vector<Frag>& out) const {
        out.clear();
        Frag cur;
        cur.us = f.us;
        for (size_t j = 0; j < f.p.size(); ++j) {
            const u32 o = f.p[j], u = o >> 1, rev = o & 1u;
            if (j && blocked.count(edge_key(f.p[j-1],o))) {
                cur.ue = -1;
                out.push_back(std::move(cur));
                cur = Frag();
                cur.us = -1;
            }
            const auto& boundaries = parts[u].cuts;
            const int n = g.nk(o);
            int at = j ? 0 : f.s;
            const int end = j+1 < f.p.size() ? n : f.e+1;
            const int pos = rev ? n-1-at : at;
            size_t k = (size_t)(std::upper_bound(boundaries.begin(), boundaries.end(), pos) - boundaries.begin());
            while (true) {
                const u32 v = ((first[u]+(u32)k) << 1) | rev;
                const int start = rev ? (k == boundaries.size() ? 0 : n-boundaries[k])
                                      : (k == 0 ? 0 : boundaries[k-1]);
                if (cur.p.empty()) cur.s = at-start;
                cur.p.push_back(v);
                cur.e = std::min(end-start,h.nk(v))-1;
                at = start+h.nk(v);
                if (at >= end) break;
                cur.ue = -1;
                out.push_back(std::move(cur));
                cur = Frag();
                cur.us = -1;
                if (rev) --k; else ++k;
            }
        }
        cur.ue = f.ue;
        out.push_back(std::move(cur));
    }

    void transport(const Graph& g, const Graph& h, Fragments& source, Fragments& dest) const {
        dest.start();
        vector<Frag> a, b, left, right;
        vector<u8> st;
        source.scan([&](const auto& A, const auto& B, const auto& state) {
            a.clear(); b.clear(); st.clear();
            for (size_t i = 0; i < A.size(); ++i) {
                if (!state[i]) { a.emplace_back(); b.emplace_back(); st.push_back(0); continue; }
                project(g,h,A[i],left);
                right.clear();
                if (state[i] == 4) project(g,h,B[i],right);
                if (left.size() == 1 && right.size() <= 1) {
                    a.push_back(std::move(left[0]));
                    if (right.empty()) b.emplace_back();
                    else b.push_back(std::move(right[0]));
                    st.push_back(state[i]);
                } else {
                    // Spans add exactly, including both mates if they could not
                    // be joined. A cut piece is not a full-length insert.
                    for (auto& x : left) { a.push_back(std::move(x)); b.emplace_back(); st.push_back(1); }
                    for (auto& x : right) { a.push_back(std::move(x)); b.emplace_back(); st.push_back(2); }
                }
            }
            dest.append(h,st,a,b);
        });
    }
};

// The observed insert current on a port and its reflected port agree exactly.
struct Current {
    vector<array<u64,4>> weight;
    u64 intact=0, full=0, separate=0, partial=0;
    static size_t slot(const Graph& g,u32 u,u32 v) {
        const auto& z=g.nx[u];
        for (size_t j=0;j<z.size() && j<4;++j) if (z[j]==v) return j;
        throw std::logic_error("insert follows a missing edge");
    }
    void collect(const Graph& g,Fragments& src,Fragments& joined,const Cfg& cf) {
        weight.resize(g.nx.size());
        auto take=[&](const Frag& f) {
            for (size_t i=1;i<f.p.size();++i) {
                u32 u=f.p[i-1],v=f.p[i];
                ++weight[u][slot(g,u,v)];
                if (u!=(v^1u)) ++weight[v^1u][slot(g,v^1u,u^1u)];
            }
            return (u64)std::max(1.,extent(g,f));
        };
        joined.start();
        src.scan([&](auto& a,auto& b,auto& st){
            for (size_t i=0;i<st.size();++i) {
                if (!st[i]) continue;
                if (st[i]==4) {
                    Frag f;
                    if (join_mates(g,a[i],b[i],cf.gapmax*3/2,f)) {a[i]=std::move(f);st[i]=3;}
                }
                if (st[i]==4) {separate+=take(a[i])+take(b[i]);++partial;}
                else {intact+=take(a[i]);++full;}
            }
            joined.append(g,st,a,b);
        });
    }
    double reach(double fallback) const {
        return full?(double)intact/full:partial?(double)separate/partial:fallback;
    }
    vector<u32> backbone(const Graph& g) const {
        vector<u32> out(g.nx.size(),UINT32_MAX);
        for (u32 u=0;u<out.size();++u) {
            u64 best=0;
            for (size_t j=0;j<g.nx[u].size();++j) {
                u64 w=weight[u][j];
                if (w>best) {best=w;out[u]=g.nx[u][j];}
                else if (w==best) out[u]=UINT32_MAX;
            }
        }
        for (u32 u=0;u<out.size();++u) {
            const auto v=out[u];
            if (v!=UINT32_MAX && ((v>>1)==(u>>1) || out[v^1u]!=(u^1u))) out[u]=UINT32_MAX;
        }
        return out;
    }
};

// An open region is assigned a likelihood using all other physical trails.
// Its reading frame is contrasted with the same bases parsed neutrally.
struct Scan {
    static constexpr int letters = 4*4*4;
    static constexpr int begin = letters;
    struct Table {
        struct Row { array<int64_t,letters> c{}; int64_t n=0; };
        array<Row,letters+1> rows{};
        void add(int z,int w,int delta) {
            auto& v=rows[z];v.c[w]+=delta;v.n+=delta;
        }
        void observe(const string& q,int z,int b,int delta) {
            int p=begin;
            for (int j=z;j<=b-3;j+=3) {
                const int w=triplet(q,j);
                if (w==letters) throw std::logic_error("unknown base in a phase seed");
                add(begin,w,delta);
                if (p!=begin) add(p,w,delta);
                p=w;
            }
        }
        double p(int a,int b,int width) const {
            const auto& v=rows[a];
            return (v.c[b]+0.5)/(v.n+0.5*width);
        }
    } sense,null;
    static int triplet(const string& q,int j) {
        int a=BASE_LUT[(u8)q[j]],b=BASE_LUT[(u8)q[j+1]],c=BASE_LUT[(u8)q[j+2]];
        return (a|b|c)>=4?letters:(a*4+b)*4+c;
    }
    void observe(const string& s,const string& r,const vector<Domain>& seeds,int delta) {
        const int n=(int)s.size();
        for (auto t:seeds) {
            for (int h : {0,1}) {
                const auto& q=h?r:s;
                const int a=h?n-t.b:t.a,b=h?n-t.a:t.b;
                if (h==t.strand) sense.observe(q,a,b,delta);
                for (int f=0;f<3;++f) null.observe(q,a+f,b,delta);
            }
        }
    }
    double ratio(int a,int b) const {
        // The standard nuclear code has three termination triplets.
        return std::log(sense.p(a,b,letters-3)/null.p(a,b,letters));
    }
    vector<Domain> call(const string& s,const string& r) const {
        vector<Domain> spans;
        int n=(int)s.size();
        if (n<3) return spans;
        const double address=std::log1p(2.0*(n-2));
        // An unmeasured interval erases phase and immediate codon history,
        // not the evidence for a jointly coded direction. There are three
        // offsets when the next block of complete triplets is observed.
        const double restart=std::log(3.0);
        for (int h:{0,1}) {
            const auto& q=h?r:s;
            int old=0;double carry=0;
            for (int x=0,y=0;x<n;x=y) {
                while (x<n && q[x]=='N') ++x;
                y=x;while (y<n && q[y]!='N') ++y;
                if (y-x<3) continue;
                int next=0;double open=0;
                for (int f=0;f<3;++f) {
                    int a=x+f,last=begin;double best=0;
                    for (int j=x+f;;j+=3) {
                        const int w=j<=y-3?triplet(q,j):letters;
                        if (w!=letters && !stop(q[j],q[j+1],q[j+2])) {
                            const double start=ratio(begin,w);
                            const double more=last==begin?start:best+ratio(last,w);
                            if (j==x+f && carry>restart) {a=old;best=start+(carry-restart);}
                            else if (last==begin || start>more) {a=j;best=start;}
                            else best=more;
                            last=w;
                        } else {
                            if (last!=begin && best>address) spans.push_back({h?n-j:a,h?n-a:j,best-address,h});
                            if (j>y-3) {
                                if (last!=begin && best>open) {open=best;next=a;}
                                break;
                            }
                            last=begin;
                        }
                    }
                }
                old=next;carry=open;
            }
        }
        return independent(spans);
    }
};

// A rare contact that merges distinct areas of support is different from
// an alternative spelling that is already internal to one such area.
struct Filtration {
    struct Port { u64 best=0; u32 next=UINT32_MAX; unsigned degree=0; };
    struct Edge { u32 u,v; u64 current; };
    struct Cut { u32 x,y,u,v; u64 level; };
    struct Forest {
        vector<u32> parent, size;
        explicit Forest(size_t n):parent(n),size(n,1) {std::iota(parent.begin(),parent.end(),0u);}
        u32 root(u32 u) {
            while (parent[u]!=u) {parent[u]=parent[parent[u]];u=parent[u];}
            return u;
        }
        void link(u32 a,u32 b) {
            a=root(a);b=root(b);
            if (a==b) return;
            if (size[a]<size[b]) std::swap(a,b);
            parent[b]=a;size[a]+=size[b];
        }
    };
    static u64 canonical(u32 x,u32 y) {
        return std::min(edge_key(x,y),edge_key(y^1u,x^1u));
    }
    static void separate(const Graph& g,const Current& flow,Partition& map,vector<u32>& route) {
        vector<Port> port(g.nx.size());
        vector<Edge> arcs;
        for (u32 x=0;x<port.size();++x) {
            auto& p=port[x];
            for (size_t i=0;i<g.nx[x].size();++i) {
                const u64 w=flow.weight[x][i];
                if (!w) continue;
                ++p.degree;p.next=g.nx[x][i];p.best=std::max(p.best,w);
                arcs.push_back({x,p.next,w});
            }
        }
        vector<Cut> candidates;
        vector<Edge> arm;
        for (const auto& e:arcs) {
            if (e.current==port[e.u].best) continue;
            arm.clear();arm.push_back(e);
            u32 y=e.v;
            while (port[y^1u].degree==1 && port[y].degree==1) {
                if (arm.size()>port.size()) throw std::logic_error("invalid open corridor");
                arm.push_back({y,port[y].next,port[y].best});
                y=port[y].next;
            }
            if (arm.back().current==port[y^1u].best) continue;
            // The reverse path has the same physical center and current.
            const auto central=[&](size_t i) {
                const auto& a=arm[i];
                const size_t d=std::max(i,arm.size()-1-i);
                return std::make_tuple(a.current,d,canonical(a.u,a.v));
            };
            size_t best=0;
            for (size_t j=1;j<arm.size();++j) if (central(j)<central(best)) best=j;
            const auto& a=arm[best];
            candidates.push_back({e.u,y,a.u,a.v,a.current});
        }
        if (candidates.empty()) return;
        std::sort(arcs.begin(),arcs.end(),[](const Edge& a,const Edge& b){return a.current>b.current;});
        std::sort(candidates.begin(),candidates.end(),[](const Cut& a,const Cut& b){return a.level>b.level;});
        Forest forest(port.size());
        size_t i=0;
        for (auto t:candidates) {
            // All contacts at exactly this height are simultaneous.
            while (i<arcs.size() && arcs[i].current>t.level) {
                forest.link(arcs[i].u,arcs[i].v);++i;
            }
            if (forest.root(t.x)==forest.root(t.y)) continue;
            const u32 u=t.u,v=t.v;
            map.blocked[edge_key(u,v)]=map.blocked[edge_key(v^1u,u^1u)]=true;
            if (route[u]==v) {route[u]=UINT32_MAX;route[v^1u]=UINT32_MAX;}
        }
    }
};

struct Route {
    vector<u32> path;
    vector<int> origin;
    vector<int64_t> depth;
    vector<Domain> domains;

    void separate(const Graph& g,const Current& flow,Partition& map) {
        std::partial_sum(depth.begin(),depth.end(),depth.begin());
        for (size_t d=1;d<domains.size();++d) {
            const int left=domains[d-1].b, right=domains[d].a;
            // A cut after k-mer start i-1 spells through i+K-2 on the left;
            // for an edge its successor begins at i+hop on the right.
            const int lo=std::max(1,left-(K-1));
            const int hi=std::min((int)depth.size()-2,right);
            if (lo>hi) continue;
            size_t j=(size_t)(std::lower_bound(origin.begin(),origin.end(),lo)-origin.begin());
            if (j) --j;
            std::tuple<u64,int64_t,int> best{UINT64_MAX,INT64_MAX,INT_MAX};
            size_t pos=0;
            for (;j<path.size() && origin[j]<hi;++j) {
                u32 u=path[j];int end=origin[j]+g.nk(u);
                for (int i=std::max(lo,origin[j]+1);i<=std::min(end,hi);++i) {
                    int skip=0;
                    u64 count=(u64)depth[i];
                    if (i==end) {
                        if (j+1==path.size()) continue;
                        skip=origin[j+1]-i;
                        if (i+skip>right) continue;
                        count=flow.weight[u][Current::slot(g,u,path[j+1])];
                    }
                    int64_t dist=std::abs(2LL*i+skip+K-1-left-right);
                    auto key=std::make_tuple(count,dist,i);
                    if (key<best) {best=key;pos=j;}
                }
            }
            if (std::get<0>(best)==UINT64_MAX) continue;
            u32 u=path[pos];int k=std::get<2>(best)-origin[pos];
            if (k==g.nk(u)) {
                u32 v=path[pos+1];
                map.blocked[edge_key(u,v)]=map.blocked[edge_key(v^1u,u^1u)]=true;
            } else map.parts[u>>1].cuts.push_back((u&1u)?g.nk(u)-k:k);
        }
    }
};

// Infer a marker-free continuation only if the two observed peaks have
// separated current. Learn its predictive value from other physical trails.
struct Saddles {
    struct Bond {
        int i,skip;
        size_t j;
        u64 current;
        int64_t center() const {return 2LL*i+K-1+skip;}
    };
    struct Visit {
        Bond bond;
        double evidence;
        bool interior;
        size_t rank=0;
    };
    struct Best {
        size_t idx=SIZE_MAX;
        double score=0;
        void add(size_t i,double a){
            if (a>score || (a==score && a>0 && i<idx)) {idx=i;score=a;}
        }
    };
    // Prefix-sum maximization, with tied observations pooled. A leaf can
    // enter a chosen prefix only as a complete score class.
    struct Rule {
        struct Summary {
            int64_t net=0,best=0;
            size_t end=0;
        };
        size_t base=1;
        vector<Summary> tree;
        explicit Rule(size_t size){
            while(base<size) base*=2;
            tree.resize(base*2);
        }
        void add(const vector<Visit>& v,int sign){
            for(const auto& e:v){
                size_t i=base+e.rank;
                auto& s=tree[i];s.net+=e.interior?sign:-sign;
                s.best=std::max<int64_t>(0,s.net);s.end=s.net>0?e.rank+1:0;
                for(i/=2;i>0;i/=2){
                    const auto& a=tree[2*i];const auto& b=tree[2*i+1];
                    const auto both=a.net+b.best;
                    tree[i]={a.net+b.net,std::max(a.best,both),both>a.best?b.end:a.end};
                }
            }
        }
        size_t end() const {return tree[1].end;}
    };
    static vector<Bond> sample(const Graph& g,const Current& f,const Route& t){
        vector<Bond> out;
        for(size_t j=0;j<t.path.size();++j){
            const u32 u=t.path[j];
            int n=g.nk(u);
            for(int k=1;k<n;++k){
                int i=t.origin[j]+k;
                out.push_back({i,0,j,(u64)t.depth[i]});
            }
            if(j+1<t.path.size()){
                const u32 v=t.path[j+1];
                out.push_back({t.origin[j]+n,g.hop(u,v),j,f.weight[u][Current::slot(g,u,v)]});
            }
        }
        return out;
    }
    // At each contact compare its current with the smaller of the peaks
    // reachable on either side without passing through a weaker contact.
    // Increasing stack levels give both peaks in two linear scans.
    struct Basin { u64 level,peak; };
    static vector<double> salience(const vector<Bond>& sites){
        vector<double> signal(sites.size());
        vector<Basin> stack;
        for(bool reverse:{false,true}){
            stack.clear();
            for(size_t k=0;k<sites.size();++k){
                size_t j=reverse?sites.size()-1-k:k;
                const u64 c=sites[j].current;
                Basin region{c,c};
                while(!stack.empty() && stack.back().level>=c){
                    region.peak=std::max(region.peak,stack.back().peak);
                    stack.pop_back();
                }
                const double part=region.peak?(double)(region.peak-c)/(double)region.peak:0;
                signal[j]=reverse?std::min(signal[j],part):part;
                stack.push_back(region);
            }
        }
        return signal;
    }
    static vector<Visit> features(const vector<Bond>& sites,const vector<Domain>& d){
        vector<Visit> out;
        if (d.empty())return out;
        auto x=salience(sites);
        size_t i=0;
        for(size_t k=0;k<=d.size();++k){
            const int a=k?d[k-1].b:0;
            const int b=k<d.size()?d[k].a:INT_MAX;
            Best best;
            for(;i<sites.size() && sites[i].center()<=2LL*b;++i){
                const auto& q=sites[i];
                if(q.center()<2LL*a || q.i+K-1<a || q.i+q.skip>b)continue;
                best.add(k==d.size()?sites.size()-1-i:i,x[i]);
            }
            if (best.idx==SIZE_MAX)continue;
            const auto j=k==d.size()?sites.size()-1-best.idx:best.idx;
            out.push_back({sites[j],best.score,k!=0 && k!=d.size()});
        }
        return out;
    }
    static void decide(vector<vector<Visit>>& population,const vector<Route>& routes,
                       const Graph& g,Partition& map){
        vector<double> keys;
        for(const auto& v:population)for(const auto& e:v)keys.push_back(-e.evidence);
        std::sort(keys.begin(),keys.end());
        keys.erase(std::unique(keys.begin(),keys.end()),keys.end());
        // A marker-to-marker opportunity is positive. Each unpaired
        // exterior is negative in training; this deliberately assumes
        // that unobserved neighboring coding markers are uncommon.
        // Choose the prefix maximizing correct calls on other trails.
        Rule rule(keys.size());
        for(auto& v:population){
            for(auto& e:v)e.rank=(size_t)(std::lower_bound(keys.begin(),keys.end(),-e.evidence)-keys.begin());
            rule.add(v,1);
        }
        for(size_t j=0;j<population.size();++j){
            const auto& v=population[j];const auto& t=routes[j];
            rule.add(v,-1);
            for(const auto& q:v){
                if (q.interior || q.rank>=rule.end())continue;
                const auto& b=q.bond;
                const u32 u=t.path[b.j];const int k=b.i-t.origin[b.j];
                if(k==g.nk(u)){
                    const u32 a=t.path[b.j+1];
                    map.blocked[edge_key(u,a)]=map.blocked[edge_key(a^1u,u^1u)]=true;
                }else map.parts[u>>1].cuts.push_back((u&1u)?g.nk(u)-k:k);
            }
            rule.add(v,1);
        }
    }
};

struct Block { u32 route=UINT32_MAX; int offset=0; u32 sign=0; };
static inline void partition(const Graph& g,Fragments& joined,const Current& flow,Partition& map,int threads) {
    threads = std::max(1, threads);
    auto out=flow.backbone(g);
    Filtration::separate(g,flow,map,out);
    // Training reduces exact integer sufficient statistics. Each worker
    // then subtracts a single trail from its own copy, never from a table
    // visible to another inference.
    vector<Scan> tables(threads);
    vector<std::exception_ptr> errors(threads);
    auto visit=[&](auto action){
#pragma omp parallel for schedule(dynamic) num_threads(threads)
        for (u32 start=0;start<out.size();++start) {
            if (out[start^1u]!=UINT32_MAX || (g.stranded && (start&1u))) continue;
            const int t=wpe_tid();
            if (errors[t]) continue;
            try {
                vector<u32> path;
                for (u32 u=start;u!=UINT32_MAX;u=out[u]) path.push_back(u);
                if (!g.stranded && (path.back()^1u)<start) continue;
                const auto seq=spell(g,path);
                const auto seeds=domains(seq);
                action(t,path,seq,seeds);
            } catch (...) {errors[t]=std::current_exception();}
        }
        for (auto e:errors) if(e) std::rethrow_exception(e);
    };
    visit([&](int t,const auto&,const string& s,const auto& seeds){
        if (!seeds.empty()) tables[t].observe(s,revcomp(s),seeds,1);
    });
    auto merge=[](Scan::Table& a,const Scan::Table& b){
        for (int j=0;j<=Scan::letters;++j) {
            a.rows[j].n+=b.rows[j].n;
            for (int k=0;k<Scan::letters;++k) a.rows[j].c[k]+=b.rows[j].c[k];
        }
    };
    for (int j=1;j<threads;++j) {
        merge(tables.front().sense,tables[j].sense);
        merge(tables.front().null,tables[j].null);
    }
    for (int j=1;j<threads;++j) tables[j]=tables.front();
    vector<Route> candidates;
    vector<vector<Route>> lane(threads);
    visit([&](int t,auto& path,const string& s,const auto& seeds){
        const auto r=revcomp(s);
        auto& scan=tables[t];
        scan.observe(s,r,seeds,-1);
        auto spans=scan.call(s,r);
        scan.observe(s,r,seeds,1);
        if (spans.empty()) return;
        auto& a=lane[t].emplace_back();
        a.domains=std::move(spans);
        a.path=std::move(path);
        a.depth.assign(s.size()-(K-1)+1,0);
    });
    for (auto& routes:lane) for (auto& t:routes) candidates.push_back(std::move(t));
    std::sort(candidates.begin(),candidates.end(),[](const Route& a,const Route& b){
        return a.path.front()<b.path.front();
    });
    vector<Block> block(g.n());
    for (size_t i=0;i<candidates.size();++i) {
        auto& t=candidates[i];
        int at=0;
        for (size_t j=0;j<t.path.size();++j) {
            const u32 u=t.path[j];
            if (j) at+=g.hop(t.path[j-1],u);
            if (block[u>>1].route!=UINT32_MAX) throw std::logic_error("non-disjoint principal paths");
            block[u>>1]={(u32)i,at,u&1u};
            t.origin.push_back(at);
            at+=g.nk(u);
        }
        if ((size_t)at+1!=t.depth.size()) throw std::logic_error("trail extent mismatch");
    }
    // Only trails with a marker need basewise arrays.
    auto add=[&](const Frag& f){
        for (size_t i=0;i<f.p.size();++i) {
            const u32 u=f.p[i];
            auto [r,pos,sign]=block[u>>1];
            if (r==UINT32_MAX) continue;
            const int n=g.nk(u);
            int a=i?0:f.s,b=i+1==f.p.size()?f.e+1:n;
            if (a>=b) continue;
            if ((u&1u)!=sign) {int x=n-b;b=n-a;a=x;}
            auto& delta=candidates[r].depth;
            ++delta[pos+a+1];--delta[pos+b];
        }
    };
    if (!candidates.empty()) joined.scan([&](auto& a,auto& b,auto& st) {
        for (size_t i=0;i<st.size();++i) {
            if (st[i]) add(a[i]);
            if (st[i]==4) add(b[i]);
        }
    });
    map.parts.resize(g.n());
    vector<vector<Saddles::Visit>> population;
    for(auto& t:candidates){
        t.separate(g,flow,map);
        population.push_back(Saddles::features(Saddles::sample(g,flow,t),t.domains));
    }
    Saddles::decide(population,candidates,g,map);
    map.index(g);
}

static inline void build(Graph& g, Fragments& fragments, PathBook& book, Cfg& cf, double mean) {
    Fragments joined(cf.tmp_dir);
    Partition map;
    double reach;
    {
        Current flow;
        flow.collect(g,fragments,joined,cf);
        partition(g,joined,flow,map,cf.th);
        reach=flow.reach(std::max(1.,2*mean-K+1));
    }
    Graph h=map.split(g);
    Fragments projected(cf.tmp_dir);
    map.transport(g,h,joined,projected);
    g=std::move(h);
    book.build(g,projected,cf,mean);
    cf.reach=reach;
}
} // namespace wpe::flow
