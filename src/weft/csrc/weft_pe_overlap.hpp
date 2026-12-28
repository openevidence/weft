// Maximal chains of unique, reciprocal, variable-order overlaps of open ports.
#pragma once
#include "weft_pe_graph.hpp"

namespace wpe::overlap {
struct End {
    u64 key;
    u32 out;
    bool operator<(const End& b) const { return std::tie(key, out) < std::tie(b.key, b.out); }
};
struct Link {
    u32 next = UINT32_MAX;
    int order = 0;
};
struct Placement { u32 node = UINT32_MAX; int offset = 0; };

// Count all copies of every proposed overlap, including interior copies,
// by one pass over the physical compact strings. Failure links account for
// nested words. Each assigned edge label is also a terminal state here.
struct Occurrence {
    struct Node {
        array<u32,4> next{};
        u32 fail=0;
        u64 count=0;
    };
    vector<Node> trie{Node{}};
    u32 add(u64 bits,int k) {
        u32 at=0;
        for (int j=k-1;j>=0;--j) {
            const size_t symbol=(bits>>(2*j))&3u;
            if (!trie[at].next[symbol]) {
                if (trie.size()>=UINT32_MAX) throw std::overflow_error("overlap index too large");
                trie[at].next[symbol]=(u32)trie.size();
                trie.emplace_back();
            }
            at=trie[at].next[symbol];
        }
        return at;
    }
    void count(const Graph& g) {
        vector<u32> queue;
        for (u32 child:trie[0].next) if (child) queue.push_back(child);
        for (size_t i=0;i<queue.size();++i) {
            Node& u=trie[queue[i]];
            for (int c=0;c<4;++c) {
                auto& child=u.next[c];
                const auto f=trie[u.fail].next[c];
                if (!child) child=f;
                else {trie[child].fail=f;queue.push_back(child);}
            }
        }
        for (size_t j=0;j<g.n();++j) {
            u32 at=0;
            for (u64 r=g.S.off[j];r<g.S.off[j+1];++r) {
                at=trie[at].next[g.S.base(r)];
                ++trie[at].count;
            }
        }
        for (size_t i=queue.size();i;) {
            const auto& u=trie[queue[--i]];
            trie[u.fail].count+=u.count;
        }
    }
};

struct Chains {
    vector<Link> link;
    vector<Placement> port;
    size_t merged = 0;
    u64 filled = 0;

    static vector<End> ends(const Graph& g) {
        vector<End> result;
        for (u32 u = 0; u < g.nx.size(); ++u) if (g.nx[u].empty()) {
            // The end stored at u is read inwards, along u^1.
            const size_t a = u >> 1;
            u64 key = (u & 1u) ? g.S.word(g.S.off[a]) : rcbits(g.S.word(g.S.off[a+1]-K), K);
            if (g.stranded) key |= (u64)(u & 1u) << (2*K);
            result.push_back({key, u});
        }
        std::sort(result.begin(), result.end());
        return result;
    }

    // A linear spelling imposes a strict order on its successive blocks.
    // Build that order on the entire graph, including all nominated joins
    // at once. A proposed join internal to a strongly connected component
    // has a directed return: it cannot establish this order. Measured
    // adjacencies themselves are never removed here.
    void order(const Graph& g) {
        const size_t n=g.nx.size();
        vector<u8> seen(n);
        vector<u32> finish;
        struct Step { u32 u; size_t at; };
        vector<Step> path;
        auto degree=[&](u32 u) -> size_t {return link[u].order ? 1 : g.nx[u].size();};
        auto next=[&](u32 u,size_t i) {return link[u].order ? link[u].next : g.nx[u][i];};
        for (u32 start=0;start<n;++start) {
            if (seen[start]) continue;
            path.push_back({start,0});seen[start]=1;
            while (!path.empty()) {
                auto& [u,i]=path.back();
                if (i==degree(u)) {finish.push_back(u);path.pop_back();continue;}
                const u32 v=next(u,i++);
                if (!seen[v]) {seen[v]=1;path.push_back({v,0});}
            }
        }
        vector<u32> root(n,UINT32_MAX),queue;
        for (size_t j=finish.size();j;) {
            const u32 start=finish[--j];
            if (root[start]!=UINT32_MAX) continue;
            queue.clear();queue.push_back(start);root[start]=start;
            for (size_t k=0;k<queue.size();++k) {
                // Each arc u -> v has its complement (v^1) -> (u^1).
                const u32 u=queue[k]^1u;
                for (size_t i=0;i<degree(u);++i) {
                    const u32 v=next(u,i)^1u;
                    if (root[v]==UINT32_MAX) {root[v]=start;queue.push_back(v);}
                }
            }
        }
        for (u32 u=0;u<n;++u)
            if (link[u].order && root[u]==root[link[u].next]) link[u]={};
    }

    void fit(const Graph& g, int threads, double footprint) {
        const vector<End> words = ends(g);
        link.assign(g.nx.size(), {});
        if (words.size() < 2) return;
        constexpr u64 face = (u64)1 << (2*K);
        const u64 flip = g.stranded ? face : 0;
        (void)threads;
#pragma omp parallel for num_threads(threads) schedule(static)
        for (size_t i = 0; i < words.size(); ++i) {
            const auto [w, u] = words[i];
            for (int k = K-1; k > 0; --k) {
                const int shift = 2*(K-k);
                const u64 b = (w & KM) >> shift;
                const u64 wanted = ((w & face) ^ flip) | (rcbits(b, k) << shift);
                const auto it = std::lower_bound(words.begin(), words.end(), End{wanted, 0});
                if (it == words.end() || (it->key >> shift) != (wanted >> shift)) continue;
                // Do not reassign a repeated longest alignment to a shorter one.
                if (it+1 != words.end() && ((it+1)->key >> shift) == (wanted >> shift)) break;
                if ((it->out >> 1) == (u >> 1)) break;
                link[u] = {it->out ^ 1u, k};
                break;
            }
        }
        // A longest alignment in just one direction is not sufficient. Clearing
        // a nonreciprocal arc cannot invalidate an already reciprocal pair.
        for (u32 u = 0; u < link.size(); ++u) {
            auto [v,k] = link[u];
            if (k && (link[v^1u].next != (u^1u) || link[v^1u].order != k)) link[u] = {};
        }
        struct Request {u32 u,v,left,right;};
        vector<Request> requests;
        Occurrence copies;
        for (const auto& e:words) {
            const u32 u=e.out;
            auto [v,k]=link[u];
            if (!k || (g.stranded ? ((u&1u)!=0) : (u>(v^1u)))) continue;
            const u64 a=(e.key&KM)>>(2*(K-k));
            const u32 l=copies.add(rcbits(a,k),k);
            const u32 r=g.stranded?0:copies.add(a,k);
            requests.push_back({u,v,l,r});
        }
        if (!requests.empty()) copies.count(g);
        for (const auto& r:requests) {
            const u64 n=copies.trie[r.left].count+(r.right?copies.trie[r.right].count:0);
            if (n<2) throw std::logic_error("terminal occurrence count mismatch");
            // A reciprocal edge has a single candidate partner. Price its
            // order and the absence of measured crossings: an arm covering
            // w word starts could observe these h empty ones or the edge
            // between them in w-1+h ways.
            const int k=link[r.u].order;
            const double rate=(g.cov[r.u>>1]+(double)g.cov[r.v>>1])/(2.0*std::max(1.0,footprint));
            const double charge=std::log((double)(K-1))+rate*(footprint-1+(K-1-k));
            const bool copy=n==2 && SharedSpan::evidence(g.seq(r.u),g.seq(r.v),k)>charge;
            if (!copy) {link[r.u]={};link[r.v^1u]={};}
        }
        order(g);
    }

    Graph collapse(const Graph& g) {
        Graph h;
        h.stranded = g.stranded;
        h.S.reserve(g.n(), g.S.off.back());
        h.cov.reserve(g.n());
        port.assign(2*g.n(), {});
        auto chain = [&](u32 start, bool joined) {
            const u32 id = (u32)h.n() * 2;
            string s;
            int skip = 0;
            double total = 0;
            u32 u = start;
            for (;;) {
                const int n = g.nk(u);
                const size_t offset = s.size() - (size_t)skip;
                if (offset + n + K-1 > INT_MAX) throw std::overflow_error("overlap chain too long");
                port[u] = {id, (int)offset};
                total += n * (double)g.cov[u >> 1];
                const auto piece = g.seq(u);
                if (skip) {
                    if (s.compare(offset, (size_t)skip, piece, 0, (size_t)skip) != 0)
                        throw std::logic_error("inconsistent terminal overlap");
                    ++merged;
                    filled += K-1-skip;
                }
                s.append(piece, (size_t)skip, string::npos);
                if (!joined || !link[u].order) break;
                skip = link[u].order;
                u = link[u].next;
            }
            h.S.push_back(s);
            h.cov.push_back((float)(total / h.nk(id)));
            for (u32 v = start;; v = link[v].next) {
                port[v^1u] = {id^1u, h.nk(id) - g.nk(v) - port[v].offset};
                if (!joined || !link[v].order) break;
            }
        };
        vector<u32> root(g.n(), UINT32_MAX);
        for (u32 v = 0; v < link.size(); ++v) {
            if (link[v^1u].order || !link[v].order || (g.stranded && (v & 1u))) continue;
            u32 i = v >> 1;
            for (u32 u = v; link[u].order;) { u = link[u].next; i = std::min(i,u >> 1); }
            root[i] = std::min(root[i],v);
        }
        // Preserve the ordering of all unaffected nodes. Isolated nodes and
        // cycles have no new terminal-to-terminal path to place.
        for (u32 i = 0; i < root.size(); ++i) {
            if (root[i] != UINT32_MAX) chain(root[i], true);
            else if (port[i*2].node == UINT32_MAX) chain(i*2, false);
        }
        if (h.n()+merged != g.n()) throw std::logic_error("non-disjoint extension chains");
        h.dead.resize(h.n());
        h.nx.resize(2*h.n());
        for (u32 x = 0; x < g.nx.size(); ++x) for (u32 y : g.nx[x]) {
            if (port[x^1u].offset || port[y].offset) throw std::logic_error("internal branch after overlap");
            const u32 u = port[x].node, v = port[y].node;
            h.nx[u].push_back(v);
            const auto it = g.gap.find(((u64)x << 32) | y);
            if (it != g.gap.end()) h.gap[((u64)u << 32) | v] = it->second;
        }
        for (auto& a : h.nx) std::sort(a.begin(), a.end());
        return h;
    }

    void project(Frag& f) const {
        f.s += port[f.p.front()].offset;
        f.e += port[f.p.back()].offset;
        for (auto& u : f.p) u = port[u].node;
    }

    void transport(const Graph& h, Fragments& src, Fragments& dst) const {
        dst.start();
        src.scan([&](auto& a, auto& b, auto& st) {
            for (size_t i = 0; i < a.size(); ++i) {
                if (st[i]) project(a[i]);
                if (st[i] == 4) project(b[i]);
            }
            dst.append(h,st,a,b);
        });
        if (src.counts != dst.counts) throw std::logic_error("lost inserts during overlap projection");
    }
};
} // namespace wpe::overlap
