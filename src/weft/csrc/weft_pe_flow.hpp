// Infer gene-sized blocks on the physical insert graph before growing any
// transcript. The frame contrast uses no gene catalog and no orientation tags.
#pragma once
#include "weft_pe_processing.hpp"
#include "weft_pe_ends.hpp"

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

// We infer a pair of endpoints even if separation itself is uncertain.
// With no break both parents retain all available words. In the observed
// contact state they need only the shortest feasible overlap. In between,
// crossing visits determine the conditional distribution of both ends.
struct Ownership {
    long double exact = 1, spread = 0, intact = 0;
    bool separate() const { return exact + spread > intact; }
    bool measured() const { return spread == 0 && intact == 0; }
    long double total() const { return exact + spread + intact; }
};

// The end of one RNA and start of the next can overlap. Keep the most
// whole visits, then the fewest common words, preferring centered ends
// and resolving any exact tie in the stored orientation. In word-start
// coordinates, the two pieces can both spell [lo,hi) around the selected seam.
struct Terminus {
    int at,lo,hi;
    vector<pair<int,int>> visits;
    // Work in word-start coordinates. After choosing a cut, x is the
    // leftward reach of the right parent and y the rightward reach of the
    // left parent. A crossing (s,e) requires x>=s or y>=e. A visit that
    // can arise on both sides has total assignment probability one. If it
    // fits only on the left, its weight is the left parent's share of
    // coverage. The joint law thus factors except for a monotone frontier;
    // suffix sums give both marginal medians in linear time.
    struct Extent {
        int room;
        long double h, gap, forced;
        vector<long double> density,tail;
        void fill(const vector<pair<int,int>>& crossed,bool reverse) {
            density.resize(room+1);tail.assign(room+2,-std::numeric_limits<long double>::infinity());
            vector<size_t> nh(room+1);
            size_t open=crossed.size();
            for(const auto& z:crossed){int s=reverse?z.second:z.first;if(s<=room)++nh[s];}
            // Probability of no new parent after d words, integrated over
            // the Gamma(h+1/2,gap) posterior of the Poisson arrival rate.
            for(int i=0;i<=room;++i){
                open-=nh[i];
                const auto r=h+.5L;
                const auto S=-r*std::log1p(i/gap);
                const auto d=-r*std::log1p(1.L/(i+gap));
                density[i]=S+std::log(-std::expm1(d)) + open*forced;
            }
            for(int i=room;i>=0;--i){
                const auto a=density[i],b=tail[i+1];
                tail[i]=std::max(a,b)+std::log1p(std::exp(-std::abs(a-b)));
            }
        }
        int median(const Extent& other, const vector<pair<int,int>>& crossed, bool reverse,
                   const Ownership& state, int atom, vector<long double>* margins=nullptr) {
            vector<int> suffix(room+2);
            for(const auto& z:crossed){
                int s=reverse?z.second:z.first,b=reverse?z.first:z.second;
                int u=std::min(room+1,s);suffix[u]=std::max(suffix[u],b);
            }
            long double peak=-std::numeric_limits<long double>::infinity();
            for(int i=room;i>=0;--i){
                int y=suffix[i+1];suffix[i]=std::max(suffix[i],y);
                if(y>other.room){density[i]=-std::numeric_limits<long double>::infinity();continue;}
                density[i]+=other.tail[y];peak=std::max(peak,density[i]);
            }
            if(!std::isfinite(peak))throw std::logic_error("no viable orientation");
            vector<long double> pref(room+1);
            long double all=0,run=0;
            for(int i=0;i<=room;++i){pref[i]=all;density[i]=std::exp(density[i]-peak);all+=density[i];}
            if(margins)margins->assign(room+1,0.L);
            int ans=-1;
            for(int i=room;i>=0;--i){
                run+=density[i];
                const auto upper = state.spread*run + (state.intact + (i <= atom ? state.exact : 0))*all;
                const auto lower = state.spread*pref[i] + (i > atom ? state.exact : 0)*all;
                if(margins)(*margins)[i]=(upper+lower>0)?(upper-lower)/(upper+lower):0.L;
                if(ans<0 && upper>=lower)ans=i;
            }
            if(ans>=0)return ans;
            throw std::logic_error("inconsistent terminal assignment");
        }
    };
    long double head=0,foot=0,gap=0;
    Ownership state{};
    vector<pair<int,int>> contained{};
    void resolve(int& L,int& R)const{
        if (state.measured()) return;
        vector<pair<int,int>> links;
        for(auto [s,e]:visits){
            if(s<lo&&e>hi)continue;
            if(s>=at||e<=at)throw std::logic_error("recorded crossing without a span");
            links.emplace_back(at-s,e-at);
        }
        for(auto [s,e]:contained){
            if(s<at && e<=at && s>=lo)links.emplace_back(at-s,0);
            if(e>at && s>=at && e<=hi)links.emplace_back(0,e-at);
        }
        const auto p=(head+.5L)/(head+foot+1);
        Extent x{at-lo,foot,gap,std::log(p),{},{}},y{hi-at,head,gap,std::log1p(-p),{},{}};
        x.fill(links,false);y.fill(links,true);
        vector<long double> mx,my;
        const int rx0=x.median(y,links,false,state,at-L,&mx);
        const int ry0=y.median(x,links,true,state,R-at,&my);
        int rx=rx0,ry=ry0;
        const auto tol=std::sqrt(std::numeric_limits<long double>::epsilon());
        for(auto [a,b]:links){
            if(a>rx0 && b>ry0 && a<=x.room && b<=y.room && mx[a]+my[b]>=-tol){
                if(mx[a]>=my[b])rx=std::max(rx,a);
                if(my[b]>=mx[a])ry=std::max(ry,b);
            }
        }
        L=at-rx;
        R=at+ry;
        for(auto [a,b]:links)if(a>at-L&&b>R-at)throw std::logic_error("two posterior medians exclude a required visit");
    }
    bool operator<(const Terminus& o)const{return at<o.at;}
    bool operator==(const Terminus& o)const{return at==o.at;}
    void fit(){
        // For a proposed first shared word x, every visit [s,e) with s<x
        // requires the left end to reach at least e. A visit crossing both
        // outside limits is unsatisfiable at every possible placement.
        auto cost=[&](int x,int y){return std::make_tuple(y-x,std::abs(2LL*at-x-y),x);};
        auto score=cost(lo,hi);
        int L=lo,R=hi,y=at;
        auto see=[&](int x){
            const auto z=cost(x,y);
            if(z<score){score=z;L=x;R=y;}
        };
        std::sort(visits.begin(),visits.end());
        for(auto [s,e]:visits){
            if(s<lo && e>hi)continue;
            if(s>=lo)see(s);
            y=std::max(y,e);
            if(y>hi)break;
        }
        if(y<=hi)see(at);
        resolve(L,R);
        lo=L;hi=R;
        vector<pair<int,int>>().swap(contained);
        vector<pair<int,int>>().swap(visits);
    }
    int boundary(int a,int b)const{
        // Give the complete visit to a single compatible origin whenever
        // possible. Wholly common visits use the nearer stored side.
        if(a<lo)return b<=hi?hi:at;
        return b<=hi&&(int64_t)a+b<=2LL*at?hi:lo;
    }
};
struct Boundaries { vector<Terminus> cuts; };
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
    void share(const Graph& g,Fragments& source){
        auto take=[&](const Frag& f){
            for(size_t i=0;i<f.p.size();++i){
                const u32 u=f.p[i];auto& v=parts[u>>1].cuts;
                if(v.empty())continue;
                const int n=g.nk(u);
                int a=i?0:f.s,b=i+1==f.p.size()?f.e+1:n;
                if(a>=b)continue;
                if(u&1u){int p=n-b;b=n-a;a=p;}
                auto it=std::upper_bound(v.begin(),v.end(),a,[](int x,const Terminus& t){return x<t.at;});
                // An adjacent non-crossing visit may be shared, too. More
                // distant cuts cannot own it: their supports are disjoint.
                if (it != v.begin()) {
                    auto& z=*std::prev(it);
                    if (!z.state.measured() && b<=z.hi) z.contained.emplace_back(a,b);
                }
                while(it!=v.end() && it->at<b){it->visits.emplace_back(a,b);++it;}
                if (it!=v.end() && !it->state.measured() && it->lo<=a) it->contained.emplace_back(a,b);
            }
        };
        if(!cuts)return;
        source.scan([&](const auto& a,const auto& b,const auto& state){
            for(size_t i=0;i<state.size();++i){if(state[i])take(a[i]);if(state[i]==4)take(b[i]);}
        });
        for(auto& p:parts){
            auto& v=p.cuts;
            for(size_t j=1;j<v.size();++j){
                auto& q=v[j-1];auto& w=v[j];
                // Adjacent shared regions must leave a private word
                // between them; split their opportunities at the midpoint.
                const int m=q.at+(w.at-q.at)/2;
                q.hi=std::min(q.hi,m);w.lo=std::max(w.lo,m+1);
            }
            for(auto& t:v)t.fit();
        }
    }
    u32 entry(u32 o) const {
        const u32 i = o >> 1;
        return (o & 1u) ? (first[i+1]-1) * 2 + 1 : first[i]*2;
    }

    Graph split(const Graph& g) const {
        Graph h;
        h.stranded = g.stranded;
        u64 bases=g.S.off.back()+cuts*(K-1);
        for(const auto& p:parts)for(const auto& t:p.cuts)bases+=t.hi-t.lo;
        h.S.reserve(first.back(),bases);
        h.cov.reserve(first.back());
        h.dead.assign(first.back(), 0);
        h.nx.resize(2*first.back());
        for (u32 i = 0; i < g.n(); ++i) {
            const auto& p = parts[i];
            const string s = g.seq(2*i);
            int a = 0;
            for (size_t k = 0; k <= p.cuts.size(); ++k) {
                int b = k == p.cuts.size() ? g.nk(2*i) : p.cuts[k].hi;
                h.S.push_back(s.substr((size_t)a, (size_t)(b-a+K-1)));
                h.cov.push_back(g.cov[i]);
                if(k<p.cuts.size())a=p.cuts[k].lo;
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
            const int a=rev?n-end:at,b=rev?n-at:end;
            auto seam=[&](size_t idx){return boundaries[idx].boundary(a,b);};
            size_t k=(size_t)(std::upper_bound(boundaries.begin(),boundaries.end(),pos,
                [&](int x,const Terminus& y){return x<y.boundary(a,b);})-boundaries.begin());
            while (true) {
                const u32 v = ((first[u]+(u32)k) << 1) | rev;
                const int start=rev?(k==boundaries.size()?0:n-boundaries[k].hi)
                                   :(k==0?0:boundaries[k-1].lo);
                const int last=rev?(k==0?n:n-seam(k-1))
                                  :(k==boundaries.size()?n:seam(k));
                if (cur.p.empty()) cur.s = at-start;
                cur.p.push_back(v);
                cur.e=std::min(end,last)-start-1;
                if(last<=at || start>at || cur.e>=h.nk(v))
                    throw std::logic_error("invalid RNA visit projection");
                at=last;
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

// A parent with n local opportunities has Binomial(n, rate) unprocessed
// molecules. Recur from a mode so the anchor mass remains representable.
// Retain only the two active marginals, not a table for every depth seen.
struct Exposure {
    struct Law {
        u64 depth = UINT64_MAX;
        vector<long double> mass, tail;
        void fit(u64 n, long double rate) {
            if (n == depth) return;
            depth = n;
            mass.resize(n + 1);
            tail.assign(n + 2, 0);
            const auto mode = (u64)((n + 1) * rate);
            mass[mode] = 1;
            for (u64 k = mode; k > 0; --k)
                mass[k - 1] = mass[k] * k * (1 - rate) / ((n - k + 1) * rate);
            for (u64 k = mode; k < n; ++k)
                mass[k + 1] = mass[k] * (n - k) * rate / ((k + 1) * (1 - rate));
            const auto total = std::accumulate(mass.begin(), mass.end(), 0.L);
            for (u64 k = n + 1; k--;) {
                mass[k] /= total;
                tail[k] = tail[k + 1] + mass[k];
            }
        }
    };
    Law lower, upper;
    vector<long double> empty;
    const long double rate;
    explicit Exposure(long double fraction) : rate(fraction) {}

    // Computational upper bound only. Let S be the largest independent
    // disjoint pair of equal prefixes of two uniform orderings of h slots.
    // P(S >= j) = C(h-j,j)/C(h,j) <= exp(-j*j/h), hence E[S] is at most
    // the Gaussian half-integral sqrt(pi*h)/2 < sqrt(h). Separation needs
    // the precursor count plus S to reach c. Markov's inequality then
    // rules out some bonds without having to expand either distribution.
    bool possible(u64 c, u64 a, u64 b, long double left, long double right) const {
        const auto width = std::sqrt((long double)std::min(a, b));
        const auto upper_bound = [&](u64 n) { return std::min((long double)c, width + rate * n); };
        return left * upper_bound(a) + right * upper_bound(b) >= c;
    }

    // Given k unprocessed molecules, r = c-k mature contacts remain on each
    // side. Two independent r-subsets of h slots are disjoint with probability
    // C(h-r,r)/C(h,r). They then require two independent coding messages.
    // If the source alone can explain every contact by a precursor, only
    // its own marker is required. This needs at least one precursor, even
    // at an unoccupied bond. Neither source is preferred a priori.
    long double probability(u64 c, u64 a, u64 b, long double left, long double right) {
        if (a > b) { std::swap(a, b); std::swap(left, right); }
        // Two unmeasured sides cannot support a decision. This also
        // recovers the zero-precursor limit when no slots are present.
        if (!a) return 0;
        if (lower.depth != a) {
            lower.fit(a, rate);
            empty.assign(a / 2 + 1, 1);
            for (u64 k = 0; k < a / 2; ++k)
                empty[k + 1] = empty[k] * (a - 2 * k) * (a - 2 * k - 1) / (a - k) / (a - k);
        }
        if (a != b) upper.fit(b, rate);
        const u64 first = c > a / 2 ? c - a / 2 : 0;
        const u64 last = std::max<u64>(1, c);
        auto origin = [&](const Law& law, long double source, long double other) {
            long double disjoint = 0;
            for (u64 k = first; k < last; ++k) disjoint += law.mass[k] * empty[c - k];
            return source * (law.tail[last] + other * disjoint);
        };
        return (origin(lower, left, right) + origin(a == b ? lower : upper, right, left)) / 2;
    }

    // Occupancy of RNA at a proposed contact. Keep precursor availability
    // as a design variable: length and orientation observations can resolve
    // a contact within a trial with precursor present, but cannot create
    // precursors. A lone parent has the same orientation on both sides.
    struct Contact {
        using Real = long double;
        Real fixed = 0, vacant = 0, active = 0, unbroken = 0;
        Real solo[2]{}, dual[2]{};
        static Real add(Real x, Real y) {
            if (y > x) std::swap(x, y);
            return std::isfinite(y) ? x + std::log1p(std::exp(y - x)) : x;
        }
        // The capture process is a nuisance. Minimize improvement over
        // leaving the RNA intact under transferable marks and under their
        // erasure. The posterior is monotone in the common likelihood
        // ratio, so the lower likelihood realizes the worst case. Ignore
        // marks in trials where no precursor was available in the first place.
        Ownership posterior(const array<Real,2>& length, Real orientation) const {
            Real marked = -std::numeric_limits<Real>::infinity();
            for (int i : {0, 1}) {
                if (solo[i]) marked = add(marked, std::log(solo[i]) + length[i]);
                if (dual[i]) marked = add(marked, std::log(dual[i]) + length[i] + orientation);
            }
            const Real physical = solo[0] + solo[1] + dual[0] + dual[1];
            if (!physical) return {fixed, 0, vacant + active};
            if (!unbroken) return {fixed, active, vacant};
            const auto split = std::min(std::log(physical), marked);
            const auto stay = std::log(unbroken);
            const auto total = add(stay, split);
            return {fixed, active*std::exp(split-total), vacant + active*std::exp(stay-total)};
        }
    };
    Contact contact(u64 c, u64 a, u64 b, long double left, long double right) {
        Contact z;
        if (!a || !b) return z;
        const auto h = std::min(a, b);
        if (c > h) throw std::logic_error("contact exceeds its shoulders");
        probability(c, a, b, left, right);
        auto side = [&](int i, const Law& law, long double source, long double other) {
            const auto mature = c <= h / 2 ? source * other * empty[c] : 0;
            z.fixed += mature * law.mass[0] / 2;
            z.vacant += (1 - mature) * law.mass[0] / 2;
            z.active += law.tail[1] / 2;
            const auto last = std::max<u64>(1, c);
            const auto through = source * law.tail[last] / 2;
            z.solo[i] = through * (1 - other);
            z.dual[i] = through * other;
            // Sum complements before adding: tiny probabilities of a broken
            // coincidence can matter when the length odds are also small.
            z.unbroken += (1 - source) * law.tail[1] / 2;
            for (u64 k = 1; k < last; ++k) {
                const auto pair = c - k <= h / 2 ? other * empty[c - k] : 0;
                const auto w = source * law.mass[k] / 2;
                z.dual[i] += w * pair;
                z.unbroken += w * (1 - pair);
            }
        };
        side(0, a <= b ? lower : upper, left, right);
        side(1, b <= a ? lower : upper, right, left);
        return z;
    }

    // Current can hide a whole interval. One precursor count and one pair
    // of disjoint mature prefixes must permit every bond in the interval,
    // so feasibility depends only on its largest height. The posterior
    // median excursion minimizes expected symmetric difference in support.
    u64 obscured(u64 c, u64 a, u64 b, long double left, long double right) {
        const auto p = probability(c, a, b, left, right);
        const auto h = std::min(a, b);
        const auto inactive = (lower.mass[0] + (a == b ? lower : upper).mass[0]) / 2;
        auto includes = [&](u64 d) {
            auto q = probability(d, a, b, left, right);
            if (d <= h / 2) q -= left * right * empty[d] * inactive;
            return q > p - q;
        };
        if (!includes(c)) return UINT64_MAX;
        u64 lo = c, hi = h;
        while (lo < hi) {
            const auto mid = hi - (hi - lo) / 2;
            if (includes(mid)) lo = mid;
            else hi = mid - 1;
        }
        return lo;
    }
};

// The observed end counts l and r can share at most c units of flow.
// The minimal union thus has l+r-c slots. Each terminal population is
// a possible source of extra slots; averaging over directions avoids
// counting unrelated competing parents as a single shared population.
// For h slots, C(h-r,l)/C(h,l) assignments do not intersect. Compare
// the mean of the two masses with its complement; preserve a tie.
static inline bool separated(u64 l,u64 r,u64 c,u64 A,u64 B){
    // Both directions must use the same rational scale. Normalize only
    // by binary powers, then compare sums on a common denominator.
    struct Odds { long double yes=1,all=1; };
    const u64 u=l+r-c;
    if(r<l)std::swap(l,r);
    const auto mass=[&](u64 h){
        if(l>h-r)return Odds{0,1};
        Odds t;
        for(u64 i=0;i<l;++i){
            int power=0;
            t.all=std::frexp(t.all*(h-i),&power);
            t.yes=std::ldexp(t.yes*(h-r-i),-power);
        }
        return t;
    };
    const auto x=mass(u+A),y=mass(u+B);
    return x.yes*y.all+y.yes*x.all>x.all*y.all;
}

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
            // A resolved neighbor is already part of the parent above
            // this level. The candidate corridor is not its own competitor.
            auto competitors=[&](u32 x,u32 exclude){
                u64 h=0;
                for(size_t j=0;j<g.nx[x].size();++j){
                    const u64 w=flow.weight[x][j];
                    if(g.nx[x][j]!=exclude && w>a.current) h+=w;
                }
                return h;
            };
            const auto l=e.current,r=arm.back().current;
            const auto A=competitors(e.u,e.v),B=competitors(y^1u,arm.back().u^1u);
            if(separated(l,r,a.current,A,B))candidates.push_back({e.u,y,a.u,a.v,a.current});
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
    vector<pair<int,int>> full;
    vector<u32> path;
    vector<int> origin;
    vector<int64_t> depth;
    vector<Domain> domains;
};

// A change of reading frame does not imply a break in observed molecules.
struct Saddles {
    struct Bond {
        int i,skip;
        size_t j;
        u64 current;
        int64_t center() const {return 2LL*i+K-1+skip;}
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
    static vector<array<u64,2>> peaks(const vector<Bond>& sites){
        vector<array<u64,2>> signal(sites.size());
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
                signal[j][reverse]=region.peak;
                stack.push_back(region);
            }
        }
        return signal;
    }
    // Each proposal references an immutable route until the graph is
    // partitioned. Evaluate its length evidence independently, then write
    // graph changes in trail order; no shared map is mutated by a worker.
    struct Proposal {
        const Route* trail;
        Bond cut;
        int a, b, begin, end;
        u64 head, foot;
        Exposure::Contact prior;
        long double direction;
        bool moved;
        Ownership state{};

        void evaluate(long double rate) {
            // An absolute majority at the measured seam fixes both medians.
            if (prior.fixed > 1 - prior.fixed) return;
            if (!prior.active) { state = {prior.fixed, 0, prior.vacant}; return; }
            const int n = (int)trail->depth.size() + K - 2;
            const auto lengths = Censored::evidence(n, a, std::min(n,b), (int)(cut.center()/2),
                                                    begin, end, trail->full, rate);
            state = prior.posterior(lengths, direction);
            // The exact-seam atom is defined at the measured contact. At
            // any other location a compatible overlap has to be inferred.
            if (moved) { state.spread += state.exact; state.exact = 0; }
        }
        void apply(const Graph& g, const Current& f, Partition& map) const {
            if (!state.separate()) return;
            const auto& t = *trail;
            const u32 u = t.path[cut.j];
            const int j = cut.i - t.origin[cut.j];
            if (j == g.nk(u)) {
                const u32 x = t.path[cut.j + 1];
                map.blocked[edge_key(u,x)] = map.blocked[edge_key(x^1u,u^1u)] = true;
                return;
            }
            const int n = g.nk(u);
            const int lo = (int)std::max<int64_t>(1, (int64_t)a - t.origin[cut.j] - (K - 1));
            const int hi = std::min(n - 1, b - t.origin[cut.j]);
            if (lo > j || hi < j) throw std::logic_error("unavailable contact");
            auto& dest = map.parts[u>>1].cuts;
            if (u & 1u) dest.push_back({n-j,n-hi,n-lo,{}});
            else dest.push_back({j,lo,hi,{}});
            auto& z = dest.back();
            z.state = state;
            // n observed word starts span n-1 bonds.
            z.gap = std::max(1., f.reach(K) - 1);
            z.head = (u & 1u) ? foot : head;
            z.foot = (u & 1u) ? head : foot;
        }
    };
    template <class Direction>
    static void propose(const Graph& g,const Current& f,const Route& t,vector<Proposal>& proposals,
                         size_t other,size_t borders,Exposure& exposure,Direction direction) {
        Cleavage::ProfileRun sign;
        const auto sites=sample(g,f,t);
        auto h=peaks(sites);
        const auto& d=t.domains;
        // Leave this trail out of the adjacent/exterior opportunity odds.
        // Use Jeffreys predictive counts. An unobserved neighbor supplies
        // no log evidence, not a separate rule for a transcript end.
        auto marked=[&](long double code){
            return (other+0.5L)/(other+0.5L+(borders+0.5L)*std::exp(-code));
        };
        size_t i=0;
        for(size_t k=0;k<=d.size();++k){
            const int a=k?d[k-1].b:0;
            const int b=k<d.size()?d[k].a:INT_MAX;
            const auto left=marked(k?d[k-1].evidence:0);
            const auto right=marked(k<d.size()?d[k].evidence:0);
            // Even a perfect mark cannot improve the conservative score
            // past its physical-only bound. With equal error costs this lets
            // us skip an interval whose strongest physical score cannot win.
            // First identify the strongest physical saddle, independently
            // of the lengths and signs that will be scored there.
            size_t best=SIZE_MAX;
            long double mark=0;
            for(;i<sites.size() && sites[i].center()<=2LL*b;++i){
                const auto& q=sites[i];
                if(q.center()<2LL*a || q.i+K-1<a || q.i+q.skip>b)continue;
                if(!exposure.possible(q.current,h[i][0],h[i][1],left,right))continue;
                const long double p=exposure.probability(q.current,h[i][0],h[i][1],left,right);
                const long double e=p-(1-p);
                if(e>mark || (best!=SIZE_MAX && e==mark && k==d.size())){mark=e;best=i;}
            }
            if(best==SIZE_MAX)continue;
            const auto u0 = h[best][0], v0 = h[best][1], c = sites[best].current;
            const auto prior = exposure.contact(c, u0, v0, left, right);
            const int n = (int)t.depth.size() + K - 2;
            const int begin = k ? d[k-1].a : 0, end = k < d.size() ? d[k].b : n;
            const auto measured = best;
            long double orientation = 0;
            // The fixed atom has no precursor. If it already holds a
            // majority of all trials, neither the decision nor any median
            // can move, even if all the remaining evidence were one-sided.
            if (prior.active && prior.fixed <= 1 - prior.fixed) {
                const auto ceiling = exposure.obscured(c, u0, v0, left, right);
                auto eligible = [&](size_t j) {
                    const auto& x = sites[j];
                    return x.center() >= 2LL*a && x.center() <= 2LL*b && x.i+K-1 >= a &&
                           x.i+x.skip <= b && x.current <= ceiling;
                };
                size_t l = best, r = best;
                if (ceiling != UINT64_MAX) {
                    while (l && eligible(l-1)) --l;
                    while (r+1 < sites.size() && eligible(r+1)) ++r;
                }
                // Minimize maximum displacement across the still possible
                // interval. Among ties keep the observed saddle closest.
                const auto middle = sites[l].center() + sites[r].center();
                auto cost = [&](size_t j) {
                    return std::make_pair(std::abs(2*sites[j].center()-middle),
                                          std::abs(sites[j].center()-sites[measured].center()));
                };
                for (size_t j = l; j <= r; ++j) if (cost(j) < cost(best)) best = j;
                if (sign.cumulative.empty()) sign = direction();
                auto logit = -std::numeric_limits<long double>::infinity();
                for (size_t j = l; j <= r; ++j)
                    logit = Censored::logadd(logit, sign.change(begin,(int)(sites[j].center()/2),end));
                orientation = logit - std::log((long double)(r-l+1));
            }
            proposals.push_back({&t, sites[best], a, b, begin, end, u0, v0, prior, orientation, best != measured});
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
    // Retain complete physical inserts separately from partial visits.
    // Only untrimmed, joined pairs following one trail throughout provide
    // a length and an ordered pair of endpoints.
    auto mark_frame=[&](const Frag& f){
        if(f.p.empty()||f.us||f.ue)return;
        auto [r,off,side]=block[f.p.front()>>1];
        if(r==UINT32_MAX)return;
        for(size_t j=1;j<f.p.size();++j)if(out[f.p[j-1]]!=f.p[j])return;
        u32 u=f.p.front(),v=f.p.back();
        auto [r2,end,opposite]=block[v>>1];
        const bool fw=(u&1)==side;
        if(r!=r2||((v&1)==opposite)!=fw)throw std::logic_error("inconsistent insert orientation");
        int a=fw?off+f.s:end+g.nk(v)-f.e-1;
        int b=fw?end+f.e+K-1:off+g.nk(u)-f.s+K-2;
        if(b<a||a<0||b>=(int)candidates[r].depth.size()+K-2)throw std::logic_error("partial physical path");
        candidates[r].full.emplace_back(a,b+1);
    };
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
            if (st[i] == 3) mark_frame(a[i]);
            if (st[i]) add(a[i]);
            if (st[i]==4) add(b[i]);
        }
    });
    map.parts.resize(g.n());
    size_t total=0;
    for(const auto& t:candidates)total+=t.domains.size()-1;
    const auto rate = processing::supply(g, [&](u32 u,u32 v) {
        return (double)flow.weight[u][Current::slot(g,u,v)];
    });
    Exposure exposure(rate);
    vector<Saddles::Proposal> proposals;
    for (auto& t : candidates) std::sort(t.full.begin(), t.full.end());
    Cleavage law;
    bool trained = false;
    for (auto& t : candidates) {
        std::partial_sum(t.depth.begin(), t.depth.end(), t.depth.begin());
        Saddles::propose(g, flow, t, proposals, total - (t.domains.size()-1),
                          2*(candidates.size()-1), exposure, [&]() {
            if (!trained) {
                law.learn(g, candidates, threads);
                trained = true;
            }
            return law.orient(g,t);
        });
    }
#pragma omp parallel for schedule(dynamic) num_threads(threads)
    for (size_t i=0; i<proposals.size(); ++i) {
        const int id = wpe_tid();
        if (errors[id]) continue;
        try { proposals[i].evaluate(rate); }
        catch (...) { errors[id] = std::current_exception(); }
    }
    for (const auto& e : errors) if (e) std::rethrow_exception(e);
    for (const auto& p : proposals) p.apply(g, flow, map);
    map.index(g);
    map.share(g,joined);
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
