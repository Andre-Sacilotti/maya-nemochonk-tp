// Project Maya - nemochonk
//
// Kept conversations with the disk tier (convo_options::disk_dir): conversations that take turns on one sequence go on
// from where they were, with their exact state, whether they waited in RAM or on disk; the limits hold; nothing is
// left in the directory; a directory that cannot be written falls back to giving conversations up.
#include "nc_convo.h"

#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace fs = std::filesystem;

int g_fail = 0;

void check(bool cond, const std::string & msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        ++g_fail;
    }
}

// A backend whose state is the tokens themselves, PAD bytes each: any byte lost or mixed up on the way is seen.
constexpr size_t PAD = 1024;
struct token_backend final : nc::backend {
    nc::backend_info                         info_{};
    int32_t                                  next_ = 1;
    std::map<int32_t, std::vector<int32_t>>  seqs, rps;

    token_backend() { info_.name = "tokens"; info_.n_vocab = 1 << 20; info_.n_embd = 8; info_.n_ctx = 1 << 20; info_.n_threads = 1; }
    static void pack(const std::vector<int32_t> & t, std::vector<uint8_t> & out) {
        const size_t at = out.size();
        out.resize(at + t.size() * PAD);
        for (size_t i = 0; i < t.size(); ++i) {
            for (size_t k = 0; k < PAD; k += 4) {
                const int32_t v = t[i] ^ (int32_t) (k * 2654435761u);
                std::memcpy(out.data() + at + i * PAD + k, &v, 4);
            }
        }
    }
    static std::vector<int32_t> unpack(const uint8_t * d, size_t n) {
        if (n % PAD) { throw nc::error("cut state"); }
        std::vector<int32_t> t(n / PAD);
        for (size_t i = 0; i < t.size(); ++i) {
            std::memcpy(&t[i], d + i * PAD, 4);
            for (size_t k = 0; k < PAD; k += 4) {
                int32_t v = 0;
                std::memcpy(&v, d + i * PAD + k, 4);
                if (v != (t[i] ^ (int32_t) (k * 2654435761u))) { throw nc::error("damaged state"); }
            }
        }
        return t;
    }
    const nc::backend_info & info() const override { return info_; }
    nc::backend_memory       memory() const override { return {}; }
    nc::backend_counters     counters() const override { return {}; }
    int32_t seq_new() override { seqs[next_] = {}; return next_++; }
    void    seq_free(int32_t s) override { seqs.erase(s); }
    void    seq_clear(int32_t s) override { seqs[s].clear(); }
    void    seq_copy(int32_t a, int32_t b) override { seqs[b] = seqs[a]; }
    int64_t seq_len(int32_t s) const override { return (int64_t) seqs.at(s).size(); }
    nc::append_result append(int32_t s, const nc::seq_input & in, const nc::append_options & opt) override {
        nc::append_result r{};
        for (int64_t i = 0; i < in.n; ++i) {
            seqs[s].push_back(in.tokens[i]);
            for (int64_t p : opt.snap_at) {
                if (p == (int64_t) seqs[s].size()) { r.snaps.push_back(rp_take(s)); }
            }
        }
        r.n_done = in.n;
        return r;
    }
    nc::restore_point rp_take(int32_t s) override {
        rps[next_] = seqs[s];
        return nc::restore_point{next_++, (int64_t) seqs[s].size(), 1024};
    }
    void rp_free(int32_t r) override { rps.erase(r); }
    void seq_restore(int32_t s, int32_t r) override { seqs[s] = rps.at(r); }
    bool state_io() const override { return true; }
    void seq_write(int32_t s, std::vector<uint8_t> & out) const override { out.clear(); pack(seqs.at(s), out); }
    void seq_read(int32_t s, const uint8_t * d, size_t n) override { seqs[s] = unpack(d, n); }
    void rp_write(int32_t r, std::vector<uint8_t> & out) const override { pack(rps.at(r), out); }
    nc::restore_point rp_read(const uint8_t * d, size_t n) override {
        rps[next_] = unpack(d, n);
        const int64_t len = (int64_t) rps[next_].size();
        return nc::restore_point{next_++, len, 1024};
    }
    uint64_t rp_bytes_at(int64_t) const override { return 1024; }
};

// One agent: its prompt grows by what it wrote and a new turn.
struct agent {
    std::vector<int32_t> ids;
    int32_t              next;
    explicit agent(int32_t id, size_t n) : next(id * 100000) { grow(n); }
    void grow(size_t n) { for (size_t i = 0; i < n; ++i) { ids.push_back(next++); } }
};

struct session {
    token_backend            be;
    std::vector<std::string> log;
    nc::convo                cv;
    explicit session(const nc::convo_options & o) : cv(be, o, [this](const std::string & s) { log.push_back(s); }) {}
    int count(const char * what) const {
        int n = 0;
        for (const auto & l : log) { n += l.find(what) != std::string::npos; }
        return n;
    }
    int64_t turn(agent & a, size_t reply = 5) {
        std::vector<int64_t> at;
        const int64_t        reused = cv.prepare(a.ids, {}, at);
        nc::append_options   ao{};
        ao.snap_at = at;
        const int64_t n = (int64_t) a.ids.size() - reused;
        const auto    r = be.append(cv.seq(), nc::seq_input{n, a.ids.data() + reused, nullptr}, ao);
        cv.read(a.ids, reused, r.n_done, r.snaps);
        check(be.seqs[cv.seq()] == a.ids, "the sequence holds exactly the prompt");
        for (size_t i = 0; i < reply; ++i) {
            a.grow(1);
            be.append(cv.seq(), nc::seq_input{1, &a.ids.back(), nullptr}, {});
            cv.written(a.ids.back());
        }
        return reused;
    }
};

nc::convo_options opts(const std::string & dir, uint64_t ram_kib, int keep = 3) {
    nc::convo_options o;
    o.every      = 100;
    o.keep_max   = keep;
    o.keep_min   = 16;
    o.keep_bytes = ram_kib << 10;
    o.disk_dir   = dir;
    return o;
}

// 4 agents taking turns (1 live + 3 kept): after the first round nobody is read from 0.
void rotate(const char * tag, const nc::convo_options & o, bool want_disk) {
    session            s(o);
    std::vector<agent> a;
    for (int i = 1; i <= 4; ++i) { a.emplace_back(i, 200 + 50 * (size_t) i); }
    uint64_t peak = 0;
    for (int round = 0; round < 6; ++round) {
        for (auto & x : a) {
            const int64_t had    = (int64_t) x.ids.size();
            if (round) { x.grow(20); }
            const int64_t reused = s.turn(x);
            check(reused == (round ? had : 0), std::string(tag) + ": round " + std::to_string(round) + " reused " +
                                                   std::to_string(reused) + " of " + std::to_string(had));
            peak = std::max(peak, s.cv.kept_bytes());
            check(s.cv.kept_bytes() <= o.keep_bytes, std::string(tag) + ": the RAM limit holds");
        }
    }
    check(s.cv.kept() == 3, std::string(tag) + ": 3 kept");
    check((s.count("from disk") > 0) == want_disk, std::string(tag) + ": disk used as expected");
    check((s.cv.kept_disk_bytes() > 0) == want_disk, std::string(tag) + ": disk bytes as expected");
    if (!o.disk_dir.empty() && fs::exists(o.disk_dir)) { check(fs::is_empty(o.disk_dir), std::string(tag) + ": no file is left behind"); }
    std::cout << tag << ": ok, RAM peak " << (peak >> 10) << " KiB, disk " << (s.cv.kept_disk_bytes() >> 10) << " KiB\n";
}

int main() {
    const fs::path base = fs::temp_directory_path() / ("nc_slots_" + std::to_string((unsigned long long) std::hash<std::string>{}(__TIME__) ^ (unsigned long long) (uintptr_t) &g_fail));
    fs::create_directories(base);
    const std::string dir = (base / "d").string();

    rotate("all in RAM", opts(dir, 1 << 20), false);
    rotate("one in RAM, others on disk", opts(dir, 5000), true);
    rotate("all on disk", opts(dir, 64), true);

    {   // a fifth agent: the least recently used one is given up, and read from 0 when it returns
        session s(opts(dir, 5000));
        std::vector<agent> a;
        for (int i = 1; i <= 5; ++i) { a.emplace_back(i, 300); }
        for (auto & x : a) { s.turn(x); }
        check(s.cv.kept() == 3, "five agents: 3 kept");
        check(s.turn(a[0]) == 0, "five agents: the oldest was given up");
        a[3].grow(3);
        check(s.turn(a[3]) == 305, "five agents: a recent one goes on");
    }
    {   // the disk limit: the least recently used on disk are given up, the limit holds
        nc::convo_options o = opts(dir, 64);
        o.disk_bytes        = 5000u << 10;
        session s(o);
        std::vector<agent> a;
        for (int i = 1; i <= 4; ++i) { a.emplace_back(i, 300); }
        for (int r = 0; r < 3; ++r) { for (auto & x : a) { x.grow(3); s.turn(x); check(s.cv.kept_disk_bytes() <= o.disk_bytes, "the disk limit holds"); } }
        check(s.count("no room left") > 0, "the disk limit gives conversations up");
    }
    {   // a directory that cannot be made: as without the tier, one conversation stays in RAM
        session s(opts("/proc/nc_no_such_dir", 64));
        std::vector<agent> a;
        for (int i = 1; i <= 3; ++i) { a.emplace_back(i, 300); }
        for (int r = 0; r < 2; ++r) { for (auto & x : a) { x.grow(3); s.turn(x); } }
        check(s.count("disk tier is off") == 1, "a failed write turns the tier off once");
        check(s.cv.kept() == 1 && s.cv.kept_disk_bytes() == 0, "without the tier one is kept in RAM");
        const int64_t had = (int64_t) a[1].ids.size();
        a[1].grow(3);
        check(s.turn(a[1]) == had, "the one kept in RAM goes on");
    }
    {   // keep off: as before
        nc::convo_options o = opts(dir, 64, 0);
        session s(o);
        agent x(1, 300), y(2, 300);
        s.turn(x); s.turn(y); x.grow(3);
        check(s.turn(x) == 0 && s.cv.kept() == 0, "keep_max 0 keeps nothing");
    }
    fs::remove_all(base);
    std::cout << (g_fail ? "FAILED\n" : "all passed\n");
    return g_fail ? 1 : 0;
}
