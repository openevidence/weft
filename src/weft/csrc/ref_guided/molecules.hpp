// Molecules that were sequenced, as their alignments show them, and how they are kept: those that are alike once, by
// position, in a few bytes each.
#pragma once
#include <fcntl.h>
#include <unistd.h>
#include <mutex>
#include "genome.hpp"

namespace weft::rg {
static constexpr int WAYS = 3;     // of dividing the sample into halves
static constexpr int SHORT = 300;  // bases: a longer read comes from an instrument that reads whole molecules

// One end of a read, outwards: the last bases that were aligned, and those beyond
struct Tail {
    static constexpr int IN = 16, OUT = 48;
    // An exon at the end of a read is one if it has so many right bases, less two for every wrong one; by chance in
    // less than 1%. Those of a poly(A) tail do not count: they fit wherever the genome has a few A in a row
    static constexpr int ENOUGH = 5;
    static int right(int side, int base) {
        return base != (side ? 0 : 3);
    }  // what a right base counts: A, or T at the left end
    u64 word[2] = {};
    int beyond = 0;
    int base(int k) const { return word[k >> 5] >> 2 * (k & 31) & 3; }
    int size() const { return IN + beyond; }
};

// Whose molecules some are: those of one cell. While the reads are not counted yet, also the UMI that tells which reads
// come from the same one
struct Owner {
    u32 cell = 0, n = 1;  // 0: not known; so many
    u64 umi = 0;          // two bits a base
    u8 bases = 0;         // of the UMI; 0: none
    bool operator<(const Owner& o) const { return std::tie(cell, bases, umi) < std::tie(o.cell, o.bases, o.umi); }
};

struct Molecules {
    static constexpr u8 UNTOLD = 255, MOVED = 16;  // where an annotation put an intron this is added to its right bases
    static constexpr int SPLIT = 1 << 15;  // so many are kept together
    static constexpr int GAP = 2048;       // bases: where no molecule is seen for so long there is no exon
    // Aligned stretches between introns. A pair whose mates do not overlap has a gap of unknown content after its first
    // cut blocks.
    vector<Block> block;
    vector<u8> right;  // for each block: right bases beside the intron after it, see Reads
    vector<u32> first{0};
    vector<int> cut;
    vector<u16> info;  // bits 0-1: strand of the transcript, 2 if unknown, and 3 if it is that of the read (only while a
                      // file is read: then 2 means the other one); bit 2: the reads fit in several places; bit 3: one
                      // read that shows a whole molecule; bits 4-6: part of the sample; bit 7: one read, not a pair
    vector<u32> copies;
    vector<u32> kinds;   // so many of these have UMIs of their own; 0 if there are none to tell copies from molecules
    vector<u16> places;  // so many in the genome fit it as well as any, as the aligner says
    vector<u8> ends;  // which of its ends have a tail: left and right end, or those of both mates if there is a gap
    vector<u32> at;   // the place of the first of these
    vector<Tail> tail;
    bool owned = false;    // are their owners of interest?
    vector<u32> whose{0};  // the place of the first of these, as in first
    vector<Owner> owner;
    explicit Molecules(bool owned_ = false) : owned(owned_) {}
    size_t size() const { return info.size(); }
    int blocks(size_t i) const { return first[i + 1] - first[i]; }
    const Block* operator[](size_t i) const { return &block[first[i]]; }
    int strand(size_t i) const { return info[i] & 3; }
    bool several(size_t i) const { return info[i] & 4; }
    int doubt(size_t i) const { return several(i) ? 2 : info[i] >> 8; }  // of its place: none, some, or it has several
    static int bits(int doubt) { return doubt == 2 ? 4 : doubt << 8; }
    // It is here or in another place that fits it as well, which the aligner does not tell of
    bool adrift(size_t i) const { return several(i) && places[i] == 1; }
    bool whole(size_t i) const { return info[i] & 8; }
    bool gap(size_t i) const { return cut[i] < blocks(i); }
    float weight(size_t i) const { return (float)copies[i] / places[i]; }  // of these, its share for one place
    int different(size_t i) const { return std::max(1u, kinds[i]); }       // copies are no independent evidence
    bool plain(size_t i) const { return blocks(i) == 1 + gap(i); }  // it has no introns
    // The sample is divided into 8 parts, and these into halves in several ways, any two of which share half of each
    // half. Equal molecules stay together: copies of one are no independent evidence.
    int side(size_t i, int way) const { return std::popcount((unsigned)(info[i] >> 4 & (way + 1) & 7)) & 1; }
    struct About {  // a molecule besides its blocks, its tails and its owners
        int cut;
        u16 info;
        u32 copies = 1, kinds = 0;
        u16 places = 1;
        u8 ends = 0;
    };
    About about(size_t i) const { return {cut[i], info[i], copies[i], kinds[i], places[i], ends[i]}; }
    const Tail* tails(size_t i) const { return tail.data() + at[i]; }
    void add(const Block* b, const u8* r, int n, const About& x, const Tail* t = nullptr, const Owner* o = nullptr,
             int owners = 0) {
        block.insert(block.end(), b, b + n);
        if (r)
            right.insert(right.end(), r, r + n);
        else
            right.resize(block.size(), UNTOLD);
        first.push_back(block.size());
        cut.push_back(x.cut), info.push_back(x.info), copies.push_back(x.copies), kinds.push_back(x.kinds);
        places.push_back(x.places), ends.push_back(x.ends), at.push_back(tail.size());
        if (x.ends) tail.insert(tail.end(), t, t + std::popcount(x.ends));
        if (owned) owner.insert(owner.end(), o, o + owners), whose.push_back(owner.size());
    }
    // some blocks of another one, which has the same owners
    void part(const Molecules& o, size_t i, const Block* b, int n, const About& x, const Tail* t = nullptr) {
        if (o.owned)
            add(b, nullptr, n, x, t, o.owner.data() + o.whose[i], o.whose[i + 1] - o.whose[i]);
        else
            add(b, nullptr, n, x, t);
    }
    // The key of a molecule and that of its mirror image on the other strand of the chromosome are the same
    static u64 content(const Block* b, int n, int c, int strand, int chromosome) {
        u64 h = mix(strand * 1000003ULL + c), g = mix((strand < 2 ? 1 - strand : 2) * 1000003ULL + (c < n ? n - c : n));
        for (int i = 0; i < n; ++i) {
            const Block &x = b[i], &y = b[n - 1 - i];
            h = mix(h ^ ((u64)(u32)x.first << 32 | (u32)x.second));
            g = mix(g ^ ((u64)(u32)(chromosome - y.second) << 32 | (u32)(chromosome - y.first)));
        }
        return mix(h + g + SALT);
    }
    u64 hash(size_t i) const {  // of all that is known about it but the number of its copies
        u64 h = mix((u64)info[i] << 32 | (u32)blocks(i) << 16 | (cut[i] & 0xffff));
        if (cut[i] >> 16) h = mix(h ^ (u32)cut[i]);
        for (u32 b = first[i]; b < first[i + 1]; ++b)
            h = mix(mix(h ^ ((u64)(u32)block[b].first << 32 | (u32)block[b].second)) + right[b]);
        h = mix(h ^ ((u64)places[i] << 8 | ends[i]));
        for (int k = 0; k < std::popcount((unsigned)ends[i]); ++k) {
            const Tail& t = tail[at[i] + k];
            h = mix(mix(mix(h ^ t.word[0]) ^ t.word[1]) ^ t.beyond);
        }
        return h;
    }
    bool same(size_t i, size_t j) const {
        const int n = blocks(i), t = std::popcount((unsigned)ends[i]);
        return info[i] == info[j] && n == blocks(j) && cut[i] == cut[j] && places[i] == places[j] && ends[i] == ends[j] &&
               std::equal((*this)[i], (*this)[i] + n, (*this)[j]) &&
               std::equal(&right[first[i]], &right[first[i]] + n, &right[first[j]]) &&
               std::equal(tail.data() + at[i], tail.data() + at[i] + t, tail.data() + at[j], [](const Tail& a, const Tail& b) {
                   return a.word[0] == b.word[0] && a.word[1] == b.word[1] && a.beyond == b.beyond;
               });
    }
    // Their numbers by position, those that are alike side by side
    vector<u32> order() const {
        struct Key {
            int start;
            u32 i;
            u64 hash;
        };
        vector<Key> k(size());
        for (size_t i = 0; i < size(); ++i) k[i] = {block[first[i]].first, (u32)i, hash(i)};
        std::sort(k.begin(), k.end(),
                  [](const Key& a, const Key& b) { return std::tie(a.start, a.hash, a.i) < std::tie(b.start, b.hash, b.i); });
        vector<u32> o(size());
        for (size_t i = 0; i < size(); ++i) o[i] = k[i].i;
        return o;
    }
    void clear() {
        block.clear(), right.clear(), first.assign(1, 0), cut.clear(), info.clear(), copies.clear(), kinds.clear();
        places.clear(), ends.clear(), at.clear(), tail.clear(), whose.assign(1, 0), owner.clear();
    }
    void drop() {  // the last one
        first.pop_back();
        block.resize(first.back()), right.resize(first.back()), tail.resize(at.back());
        cut.pop_back(), info.pop_back(), copies.pop_back(), kinds.pop_back(), places.pop_back(), ends.pop_back(),
            at.pop_back();
        if (owned) whose.pop_back(), owner.resize(whose.back());
    }
};

// A file without a name, which is gone when nothing lies in it any more, or when the program ends
struct Store {
    int file = -1;
    std::atomic<i64> end{0};
    Store() {
        for (const char* d : {(const char*)std::getenv("WEFT_TMPDIR"), (const char*)std::getenv("TMPDIR"), "/tmp"}) {
            if (file >= 0 || !d || !d[0]) continue;
            string name = string(d) + "/weft-XXXXXX";
            file = mkstemp(&name[0]);
            if (file < 0) continue;
            unlink(name.c_str());
            fcntl(file, F_SETFD, FD_CLOEXEC);
        }
    }
    ~Store() {
        if (file >= 0) close(file);
    }
    static std::shared_ptr<Store> open() {  // the present one
        static std::mutex one;
        static std::weak_ptr<Store> now;
        std::lock_guard<std::mutex> lock(one);
        std::shared_ptr<Store> s = now.lock();
        if (!s) now = s = std::make_shared<Store>();
        return s;
    }
};
// Bytes that are kept until they are no longer needed. They lie in a file: however many molecules a sample has, only
// those at work are in memory. Without a place for such a file, or if the disk is full, they stay in memory
class Kept {
    std::shared_ptr<Store> store;  // where they lie, and from which byte on, or
    i64 at = 0;
    std::unique_ptr<u8[]> here;  // they themselves
    size_t n = 0;
    void leave() {  // the room in the file goes back to the system
#ifdef FALLOC_FL_PUNCH_HOLE
        if (store && fallocate(store->file, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, at, n)) {
        }
#endif
        store.reset();
    }

  public:
    Kept() {}
    explicit Kept(const vector<u8>& v) : n(v.size()) {
        if (!n) return;
        store = Store::open();
        if (store->file >= 0) {
            at = store->end.fetch_add(n);
            size_t k = 0;
            while (k < n) {
                const ssize_t r = pwrite(store->file, &v[k], n - k, at + k);
                if (r < 0 && errno == EINTR) continue;
                if (r <= 0) break;
                k += r;
            }
            if (k == n) return;
            leave();
        }
        store.reset();
        here.reset(new u8[n]);
        memcpy(&here[0], &v[0], n);
    }
    Kept(Kept&& o) noexcept { swap(o); }
    Kept& operator=(Kept&& o) noexcept {
        Kept x(std::move(o));
        swap(x);
        return *this;
    }
    ~Kept() { leave(); }
    void swap(Kept& o) { store.swap(o.store), std::swap(at, o.at), here.swap(o.here), std::swap(n, o.n); }
    size_t size() const { return n; }
    const u8* read(size_t from, size_t to, vector<u8>& room) const {  // some of them, which may need the room
        if (!store) return here.get() + from;
        room.resize(to - from);
        for (size_t k = 0; k < room.size();) {
            const ssize_t r = pread(store->file, &room[k], room.size() - k, at + from + k);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) fail("cannot read the temporary file");
            k += r;
        }
        return room.data();
    }
};

class Coded {  // molecules by position, each as the differences to the one before
    static constexpr int MARK = 1024;
    struct Bytes {  // what a thread keeps to write owners, to write molecules, and to read them
        vector<u8> v;
    };
    struct Room : Bytes {};
    struct Read : Bytes {};
    Kept byte;
    vector<std::pair<int, u32>> mark;  // where the one before every so many begins, and where these are in the bytes

  public:
    static void number(vector<u8>& o, u64 x) {
        for (; x > 127; x >>= 7) o.push_back(x | 128);
        o.push_back(x);
    }
    static u64 number(const u8*& p) {
        u64 x = 0;
        for (int s = 0;; s += 7) {
            const u64 b = *p++;
            x |= (b & 127) << s;
            if (b < 128) return x;
        }
    }
    // molecule i, which begins so many bases after the one before; its owners are given if they are of interest
    static void put(vector<u8>& o, const Molecules& M, size_t i, u32 copies, u32 kinds, int after,
                    const vector<Owner>* owner = nullptr) {
        const Block* b = M[i];
        const u8* right = &M.right[M.first[i]];
        const int n = M.blocks(i);
        const u8 more = M.ends[i] | (kinds > 0) << 4 | (owner != nullptr) << 5;
        o.push_back(M.info[i]);
        number(o, (u64)(n - 1) << 4 | (M.info[i] >> 8) << 3 | M.gap(i) << 2 | (copies > 1) << 1 | (more > 0));
        number(o, after);
        if (copies > 1) number(o, copies);
        if (M.several(i)) number(o, M.places[i]);
        if (M.gap(i)) number(o, M.cut[i]);
        for (int k = 0; k < n; ++k) {
            if (k) number(o, (u64)(b[k].first - b[k - 1].second) << 5 | std::min<u8>(31, right[k - 1]));
            number(o, b[k].second - b[k].first);
        }
        if (!more) return;
        o.push_back(more);
        for (const Tail *t = M.tails(i), *end = t + std::popcount(M.ends[i]); t < end; ++t) {
            o.push_back(t->beyond);
            for (int a = 0; a < t->size(); a += 4) o.push_back(t->word[a >> 5] >> 2 * (a & 31) & 255);
        }
        if (kinds) number(o, kinds);
        if (!owner) return;
        auto& list = Own::the<Bytes>().v;
        list.clear();
        u32 before = 0;
        for (auto& x : *owner) {
            number(list, x.cell - before), before = x.cell;
            number(list, (u64)x.n << 1 | (x.bases > 0));
            if (x.bases) list.push_back(x.bases), number(list, x.umi);
        }
        number(o, list.size());
        o.insert(o.end(), list.begin(), list.end());
    }
    // adds one to others; start: where the one before begins, and then this one
    static void get(const u8*& p, Molecules& M, int& start) {
        const u8 info = *p++;
        const u64 v = number(p);
        M.info.push_back(info | (v & 8) << 5);
        const int n = (v >> 4) + 1;
        start += number(p);
        M.copies.push_back(v & 2 ? number(p) : 1);
        M.places.push_back(info & 4 ? number(p) : 1);
        M.cut.push_back(v & 4 ? number(p) : n);
        const size_t o = M.block.size();
        M.block.resize(o + n), M.right.resize(o + n);
        Block* b = &M.block[o];
        u8* right = &M.right[o];
        for (int k = 0, x = start; k < n; ++k) {
            if (k) {
                const u64 y = number(p);
                x += y >> 5;
                right[k - 1] = (y & 31) < 31 ? y & 31 : Molecules::UNTOLD;
            }
            b[k].first = x, x += number(p), b[k].second = x;
        }
        right[n - 1] = Molecules::UNTOLD;
        M.first.push_back(o + n), M.at.push_back(M.tail.size());
        const u8 more = v & 1 ? *p++ : 0, ends = more & 15;
        M.ends.push_back(ends);
        for (int k = 0; k < std::popcount(ends); ++k) {
            Tail t;
            t.beyond = *p++;
            for (int a = 0; a < t.size(); a += 4) t.word[a >> 5] |= (u64)*p++ << 2 * (a & 31);
            M.tail.push_back(t);
        }
        M.kinds.push_back(more & 16 ? number(p) : 0);
        const size_t bytes = more & 32 ? number(p) : 0;
        const u8* end = p + bytes;
        if (!M.owned) return void(p = end);
        for (u32 cell = 0; p < end;) {
            Owner x;
            x.cell = cell += number(p);
            const u64 y = number(p);
            x.n = y >> 1;
            if (y & 1) x.bases = *p++, x.umi = number(p);
            M.owner.push_back(x);
        }
        M.whose.push_back(M.owner.size());
    }

    size_t different = 0, ends = 0;  // of these, and tails of them
    int from = 0, last = 0;          // where the first and the last begin
    Coded() {}
    explicit Coded(const Molecules& M) {
        auto& code = Own::the<Room>().v;
        code.clear();
        const vector<u32> o = M.order();
        vector<Owner> owner;
        for (size_t z = 0; z < o.size();) {
            const u32 i = o[z];
            u32 copies = 0, kinds = 0;
            owner.clear();
            for (; z < o.size() && (o[z] == i || M.same(i, o[z])); ++z) {
                const u32 k = o[z];
                copies += M.copies[k], kinds += M.kinds[k];
                if (M.owned) owner.insert(owner.end(), M.owner.data() + M.whose[k], M.owner.data() + M.whose[k + 1]);
            }
            together(owner);
            const int start = M[i]->first;
            if (different && different % MARK == 0) mark.push_back({last, (u32)code.size()});
            if (!different++) from = start, last = 0;
            put(code, M, i, copies, kinds, start - last, M.owned ? &owner : nullptr), last = start;
            ends += std::popcount(M.ends[i]);
        }
        byte = Kept(code);
    }
    static void together(vector<Owner>& v) {
        std::sort(v.begin(), v.end());
        size_t w = 0;
        for (auto& x : v)
            if (w && !(v[w - 1] < x))
                v[w - 1].n += x.n;
            else
                v[w++] = x;
        v.resize(w);
    }
    size_t bytes() const { return byte.size(); }
    // adds them to others, those that begin at certain places
    void open(Molecules& M, int least = INT32_MIN, int most = INT32_MAX) const {
        auto& room = Own::the<Read>().v;
        const auto k = std::lower_bound(mark.begin(), mark.end(), std::pair<int, u32>(least, 0)),
                   z = std::upper_bound(k, mark.end(), std::pair<int, u32>(most, UINT32_MAX));
        int start = k == mark.begin() ? 0 : k[-1].first;
        const size_t from = k == mark.begin() ? 0 : k[-1].second, to = z == mark.end() ? byte.size() : z->second;
        for (const u8 *p = byte.read(from, to, room), *end = p + (to - from); p < end;) {
            get(p, M, start);
            if (start >= least && start <= most) continue;
            M.drop();
            if (start > most) return;
        }
    }
    const u8* all(vector<u8>& room) const { return byte.read(0, byte.size(), room); }
    class Reader {  // reads those between two marks at a time, and more of the file ahead
        static constexpr size_t MUCH = 1 << 20;  // bytes
        const Coded& c;
        const u8* here;  // all their bytes, if they are in memory
        vector<u8> room;
        const u8* p = nullptr;
        size_t k = 0, ahead = 0;  // the next part, and the first one that is not read yet
        int start = 0;
        size_t place(size_t i) const { return !i ? 0 : i <= c.mark.size() ? c.mark[i - 1].second : c.byte.size(); }

      public:
        explicit Reader(const Coded& c_, const u8* here_ = nullptr) : c(c_), here(here_), p(here_) {}
        bool next(Molecules& M) {
            M.clear();
            if (k > c.mark.size()) return false;
            if (!here && k == ahead) {
                for (++ahead; ahead <= c.mark.size() && place(ahead + 1) - place(k) <= MUCH;) ++ahead;
                p = c.byte.read(place(k), place(ahead), room);
            }
            for (const u8* end = p + (place(k + 1) - place(k)); p < end;) get(p, M, start);
            ++k;
            return M.size();
        }
    };
};

}  // namespace weft::rg
