#pragma once
#include "weft_pe_graph.hpp"

namespace wpe::flow {

// Compare the assignment of the observed fragment lengths to their
// start positions with a length-independent arrangement. Conditional on
// a fragment being entirely on this trail, eligibility sets are nested.
// Visit starts from right to left. In a null permutation the next group
// picks a uniform subset of still eligible lengths. A parent ending at y
// downweights an insert reaching farther by its unprocessed fraction.
// Condition on both observed marginals, not a fitted coverage profile.
struct Censored {
    using Real=long double;
    using Pair=pair<int,int>;
    static Real logadd(Real a,Real b){
        if(a<b)std::swap(a,b);
        return std::isfinite(b)?a+std::log1p(std::exp(b-a)):a;
    }
    // log E[t^J], where J is the count of beyond-end outcomes in a
    // sample of m objects drawn without replacement from g good, b bad.
    static Real tilt(int g,int b,int m,Real t){
        if(g<0||b<0||m<0||m>g+b||!(t>0&&t<=1))throw std::logic_error("impossible subset");
        if(!b||!m||t==1)return 0;
        if(!g)return m*std::log(t);
        if(m==1)return std::log((g+b*t)/(b+g));
        const int lo = std::max(0, m-g), hi = std::min(m, b);
        // Take out the first nonzero term, then sum neighboring terms
        // by their ratios. The largest possible ratio is INT_MAX squared.
        // Normalize before an update can overflow; later underflow can
        // affect only the decreasing tail since ratios are monotone.
        struct Series {
            Real term = 1, sum = 1, scale = 0;
            void next(Real rel) {
                constexpr Real room = std::numeric_limits<Real>::max()
                                      / INT_MAX / INT_MAX / 2;
                if (sum > room) {
                    scale += std::log(sum);
                    term /= sum;
                    sum = 1;
                }
                term *= rel;
                sum += term;
            }
            Real log_sum() const { return scale + std::log(sum); }
        } norm, weighted;
        for (int j = lo; j < hi; ++j) {
            const auto r = (Real)(b-j)*(m-j)/((j+1.L)*(g-m+j+1.L));
            norm.next(r);
            weighted.next(r*t);
        }
        return (lo ? lo*std::log(t) : 0) + weighted.log_sum() - norm.log_sum();
    }
    // (start, one-past-end) in nucleotide coordinates. The output is
    // the log likelihood ratio at every candidate y=lo,...,hi.
    static vector<Real> sweep(int n,int lo,int hi,vector<Pair> v,Real t){
        if(lo<0||hi<lo||hi>n)throw std::logic_error("out of range terminus");
        vector<Real> score(hi-lo+1,0);
        if(v.empty()||t==1)return score;
        if(!(t>0&&t<1))throw std::logic_error("invalid continuation probability");
        const auto log_t = std::log(t);
        if (v.size() > (size_t)INT_MAX) throw std::overflow_error("too many inserts on trail");
        std::map<int,int> hist;
        for(auto [a,b]:v){
            if(a<0||a>=b||b>n)throw std::logic_error("invalid fragment");
            ++hist[b-a];
            if(b>lo){score.front()+=log_t;if(b<=hi)score[b-lo]-=log_t;}
        }
        std::sort(v.begin(),v.end());
        for(size_t i=v.size();i;){
            const int s=v[i-1].first;
            size_t first=i-1;while(first&&v[first-1].first==s)--first;
            const int m=(int)(i-first);
            const int upper=n-s;
            auto stop=hist.upper_bound(upper);
            int total=(int)i;
            for(auto h=stop;h!=hist.end();++h)total-=h->second;
            if(total<m)throw std::logic_error("missing eligible lengths");
            int bad=0;
            auto it=stop;
            while(it!=hist.begin()){
                const auto h=std::prev(it);
                const int change=s+h->first;
                if(change<=lo)break;
                if(change>hi)bad+=h->second;
                else break;
                it=h;
            }
            Real prior=tilt(total-bad,bad,m,t);
            while(it!=hist.begin()){
                const auto h=std::prev(it);const int change=s+h->first;
                if(change<=lo)break;
                bad+=h->second;
                const auto after=tilt(total-bad,bad,m,t);
                score[change-lo]+=after-prior;
                prior=after;it=h;
            }
            score.front()-=prior;
            while(i>first){
                --i;const auto k=v[i].second-s;
                auto x=hist.find(k);if(x==hist.end())throw std::logic_error("missing length");
                if(--x->second==0)hist.erase(x);
            }
        }
        std::partial_sum(score.begin(),score.end(),score.begin());
        return score;
    }
    // Integrate uniformly over every possible end in the inter-marker
    // interval. A left-origin visit is selected by its start, a right-origin
    // one by its last base. These are competing hypotheses: never multiply
    // the two likelihoods, which would reuse visits that cross the cut.
    static array<Real,2> evidence(int n, int a, int b, int cut, int start, int end,
                                  const vector<Pair>& observed, Real rate) {
        if (cut < a || cut > b || start < 0 || start > a || end > n || end < b)
            throw std::logic_error("invalid shoulders");
        vector<Pair> left, right;
        for (auto [p,q] : observed) {
            if (start <= p && p < cut) left.emplace_back(p, q);
            if (cut < q && q <= end) right.emplace_back(n - q, n - p);
        }
        const auto mean = [](const vector<Real>& z) {
            Real total = -std::numeric_limits<Real>::infinity();
            for (auto w : z) total = logadd(total, w);
            return total - std::log((Real)z.size());
        };
        return {mean(sweep(n, a, b, std::move(left), rate)),
                mean(sweep(n, n - b, n - a, std::move(right), rate))};
    }
};

// Fit the library's orientation signal at actual fragment boundaries.
// There are K directly threaded letters on the captured side. Compare
// these and the adjacent context, not mate indices, read order or names.
struct Cleavage {
    struct Counts {
        struct Row { int64_t n[4]{},total=0; } row[2][5];
        void put(int prev,int b,int sign,int delta){
            if(b>=4)return;
            auto& z=row[sign][prev];z.n[b]+=delta;z.total+=delta;
        }
        double logit(int prev,int b)const{
            if(b>=4)return 0;
            const auto& x=row[0][prev];const auto& y=row[1][prev];
            return std::log((x.n[b]+.5)/(y.n[b]+.5)*(y.total+2)/(x.total+2));
        }
    } exposure[2],site[2][K];
    static constexpr int width=1+3*K;
    using Profile=array<double,width>;
    Profile preference{};
    // t is the coordinate of the first base seen looking into the RNA;
    // the outside is traversed backwards, in the same base alphabet.
    static int letter(const string& seq,int64_t pos,bool reverse){
        if(pos<0||pos>=(int64_t)seq.size())return 4;
        int c=BASE_LUT[(u8)seq[(size_t)pos]];return reverse&&c<4?3-c:c;
    }
    static double logp(double x){return std::min(0.,x)-std::log1p(std::exp(-std::abs(x)));}
    template<class Visitor>
    static void context(const string& seq,int t,bool reverse,int64_t a,int64_t b,Visitor visit){
        const int sign=reverse?-1:1;
        const int seed=letter(seq,t,reverse);
        for(int dir:{0,1}){
            int prev=dir?seed:4;
            for(int j=0;j<K;++j){
                const int64_t at=(int64_t)t+sign*(dir?-j-1:j);
                if(at<a||at>=b)break;
                int ch=letter(seq,at,reverse);
                if(ch>=4)break;
                visit(dir,j,prev,ch);prev=ch;
            }
        }
    }
    void possible(const string& seq,int a,int b,bool reverse,int sign,int delta){
        for(int i=a;i<b;++i){
            const int base=letter(seq,i,reverse);
            exposure[0].put(4,base,sign,delta);
            int j=i+(reverse?-1:1);if(j<a||j>=b)continue;
            const int succ=letter(seq,j,reverse);
            if(succ<4&&base<4){
                exposure[0].put(base,succ,sign,delta);
                exposure[1].put(succ,base,sign,delta);
            }
        }
    }
    // Cache the local conditional odds once per held-out trail.
    struct Features { double value[2][K][5][4]; };
    void prepare(Features& f) const {
        for (int side : {0, 1}) for (int j = 0; j < K; ++j)
            for (int p = 0; p <= 4; ++p) for (int b = 0; b < 4; ++b)
                f.value[side][j][p][b] = site[side][j].logit(p,b) - exposure[side].logit(p,b);
    }
    static Profile scores(const Features& f, const string& seq, int at, bool reverse, int a, int b) {
        Profile z{}; double sum[2]{};
        context(seq, at, reverse, a, b, [&](int h,int j,int prev,int base) {
            z[1+h*K+j] = f.value[h][j][prev][base];
        });
        for (int j = 0; j < K; ++j) {
            for (int h : {0,1}) z[1+h*K+j] = sum[h] += z[1+h*K+j];
            z[1+2*K+j] = sum[0] + sum[1];
        }
        return z;
    }
    template <class Trail, class Trial>
    void train(const string& s, const Trail& r, int delta, Trial trial) {
        if (delta) for (const auto& w : r.domains) for (int h : {0,1})
            possible(s, w.a, w.b, h, h ^ w.strand, delta);
        const auto& d = r.domains;
        for (auto [a,b] : r.full) for (int h : {0,1}) {
            const int x = h ? b - 1 : a;
            const int y = h ? b - K : a;
            const auto w = std::lower_bound(d.begin(), d.end(), y, [](const auto& span, int p) { return span.b <= p; });
            if (w == d.end() || w->a > y || w->b < y + K) continue;
            const int label = w->strand ^ h;
            if (delta) context(s, x, h, w->a, w->b, [&](int side,int j,int prev,int base) {
                site[side][j].put(prev, base, label, delta);
            });
            else trial(x, h, w->a, w->b, label);
        }
    }
    // Average over no orientation signal and all prefixes of the observed,
    // flanking and two-sided words. Each likelihood is scored on whole
    // trails left out of its count table. Deterministic blocks make the
    // result independent of scheduling without a width-by-trail matrix.
    template <class Routes>
    void learn(const Graph& graph, const Routes& r, int threads) {
        auto skip = [](int,int,int,int,int) {};
        for (const auto& t : r) train(spell(graph,t.path), t, 1, skip);
        const size_t grain = std::max<size_t>(1, (size_t)std::sqrt(r.size()));
        using Income = array<long double,width>;
        vector<Income> parts((r.size() + grain - 1) / grain);
        vector<std::exception_ptr> errors(threads);
        vector<Cleavage> workers(threads, *this);
#pragma omp parallel for schedule(dynamic) num_threads(threads)
        for (size_t j = 0; j < parts.size(); ++j) {
            const int id = wpe_tid();
            if (errors[id]) continue;
            try {
                auto& held = workers[id];
                Features f;
                for (size_t i = j * grain; i < std::min(r.size(), (j+1) * grain); ++i) {
                    const auto& t = r[i];
                    if (t.full.empty()) continue;
                    const auto seq = spell(graph,t.path);
                    held.train(seq, t, -1, skip);
                    held.prepare(f);
                    held.train(seq, t, 0, [&](int x, int h, int a, int b, int label) {
                        const auto z = scores(f, seq, x, h, a, b);
                        for (int k = 0; k < width; ++k) parts[j][k] += logp(label ? -z[k] : z[k]);
                    });
                    held.train(seq, t, 1, skip);
                }
            } catch (...) { errors[id] = std::current_exception(); }
        }
        for (const auto& e : errors) if (e) std::rethrow_exception(e);
        Income income{};
        for (const auto& row : parts) for (int k = 0; k < width; ++k) income[k] += row[k];
        const auto best = *std::max_element(income.begin(), income.end());
        long double norm = 0;
        for (auto x : income) norm += std::exp(x - best);
        for (int k = 0; k < width; ++k) preference[k] = (double)(std::exp(income[k] - best) / norm);
    }
    double combine(const Profile& z) const {
        double plus = 0, minus = 0;
        for (int i = 0; i < width; ++i) if (preference[i]) {
            plus += preference[i] * std::exp(logp(z[i]));
            minus += preference[i] * std::exp(logp(-z[i]));
        }
        if (plus > 0 && minus > 0) return std::log(plus) - std::log(minus);
        // Extremely long directional log odds may underflow in probability
        // space. Compute the identical quantity in log space instead.
        long double p = -std::numeric_limits<long double>::infinity(), q = p;
        for (int i = 0; i < width; ++i) if (preference[i]) {
            p = Censored::logadd(p, std::log(preference[i]) + logp(z[i]));
            q = Censored::logadd(q, std::log(preference[i]) + logp(-z[i]));
        }
        return (double)(p - q);
    }
    // Count one sign observation per fragment. Both terms are oriented
    // into the molecule, so the second term reverses sign. Use its midpoint
    // to assign the observation to exactly one side of every possible cut.
    struct ProfileRun {
        vector<long double> cumulative;
        static long double marginal(long double w) {
            return std::max(0.L, w) + std::log1p(std::exp(-std::abs(w))) - std::log(2.L);
        }
        long double change(int a, int i, int b) const {
            if (a > i || i > b || (size_t)b >= cumulative.size())
                throw std::logic_error("orientation interval");
            const auto x = cumulative[i] - cumulative[a], y = cumulative[b] - cumulative[i];
            return marginal(x) + marginal(y) - marginal(x+y);
        }
    };
    template <class Trail>
    ProfileRun orient(const Graph& graph, const Trail& t) const {
        const auto s = spell(graph,t.path);
        Cleavage held = *this;
        held.train(s, t, -1, [](int,int,int,int,int) {});
        Features f;
        held.prepare(f);
        ProfileRun sign;
        sign.cumulative.assign(s.size() + 1, 0);
        for (auto [a,b] : t.full) {
            const auto v = combine(scores(f,s,a,false,0,(int)s.size()))
                         - combine(scores(f,s,b-1,true,0,(int)s.size()));
            sign.cumulative[a+(b-1-a)/2+1] += v;
        }
        std::partial_sum(sign.cumulative.begin(), sign.cumulative.end(), sign.cumulative.begin());
        return sign;
    }
};

} // namespace wpe::flow
