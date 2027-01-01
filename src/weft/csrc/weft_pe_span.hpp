// A junction has one unobserved span for every pair that traverses it.
#pragma once
#include "weft_pe_base.hpp"

namespace wpe {
struct SharedSpan {
    vector<double> mass;
    const double decay=std::log(2.0);

    // Discrete hazards with the Bernoulli Jeffreys prior. At an empty risk
    // set, the survival probability halves for each further step exactly.
    explicit SharedSpan(const vector<double>& lengths) {
        size_t n=lengths.size();
        while (n && !lengths[n-1]) --n;
        mass.assign(n+1,0);
        double risk=std::accumulate(lengths.begin(),lengths.end(),0.0);
        double alive=0;
        for (size_t i=0;i<=n;++i) {
            double d=i<n?lengths[i]:0;
            const double log_total=std::log(risk+1.0);
            mass[i]=alive+(std::log(d+0.5)-log_total);
            risk-=d;
            alive+=std::log(risk+0.5)-log_total;
        }
    }
    double logp(size_t length) const {
        if (length<mass.size()) return mass[length];
        return mass.back()-decay*(length-(mass.size()-1));
    }
    // Exact log-multinomial arrangement count for any overlap order k (no u64 overflow for k > 32).
    static double evidence(const string& a,const string& b,int k) {
        if (k<=0 || (size_t)k>a.size() || (size_t)k>b.size() || a.compare(a.size()-k,(size_t)k,b,0,(size_t)k))
            return -std::numeric_limits<double>::infinity();
        array<int,4> n{};
        for(int j=0;j<k;++j){
            const auto c=BASE_LUT[(u8)b[j]];
            if(c>=n.size())return -std::numeric_limits<double>::infinity();
            ++n[c];
        }
        // Group complementary base counts (A+T) and (C+G) for exact bit-for-bit IEEE-754 RC invariance!
        const double at = std::lgamma((double)(n[0] + 1)) + std::lgamma((double)(n[3] + 1));
        const double cg = std::lgamma((double)(n[1] + 1)) + std::lgamma((double)(n[2] + 1));
        return std::lgamma((double)(k + 1)) - (at + cg);
    }
    // The displacement distribution of intact inserts does not decide if
    // two measured bases are identical. Test every possible overlap order.
    static int spelling(const string& left,const string& right) {
        int choice=0;
        double best=std::log((double)(K-1));
        for(int k=1;k<K;++k){
            const double score=evidence(left,right,k);
            if(score>best){best=score;choice=k;}
            else if(score==best)choice=0;
        }
        return choice;
    }
    template<class Iter>
    int estimate(const string& left,const string& right,Iter begin,Iter end,double rate) const {
        if (begin==end) throw std::logic_error("junction without measured displacements");
        if (int shared=spelling(left,right))return -shared;
        // Masked material is genuinely unobserved: use the distribution on
        // strictly positive spans, never a fabricated zero-length junction.
        // Observed insert lengths have already been sorted at this port.
        const int min_known=begin->known;
        const int tail=std::max(K,(int)(mass.size()-1)-min_known);
        vector<double> ll((size_t)tail+1);
        double peak=-std::numeric_limits<double>::infinity();
        for (int h=K;h<=tail;++h) {
            double x=-rate*h;
            for (auto it=begin;it!=end;++it) x+=logp((size_t)it->known+h)-logp((size_t)it->known);
            ll[h]=x;
            peak=std::max(peak,x);
        }
        const double step=(end-begin)*decay+rate;
        // Sum all remaining lengths. The step distribution beyond the last
        // observed insert is geometric, including its first moment.
        const double ratio=std::exp(-step),one=-std::expm1(-step);
        double missing=0,moment=0;
        for(int h=K;h<=tail;++h){
            const double mass=std::exp(ll[h]-peak);
            missing+=mass;moment+=mass*(h-(K-1));
        }
        const double rest=std::exp(ll[tail]-peak)*ratio/one;
        missing+=rest;moment+=rest*(tail-(K-1)+1.0/one);
        return (int)std::lround(moment/missing);
    }
};
} // namespace wpe
