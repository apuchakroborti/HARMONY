#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <queue>
#include <random>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace std;
namespace fs = std::filesystem;

struct MatrixF {
    int rows = 0;
    int cols = 0;
    vector<float> data;

    float* row_ptr(int r) { return data.data() + static_cast<size_t>(r) * cols; }
    const float* row_ptr(int r) const { return data.data() + static_cast<size_t>(r) * cols; }
};

struct MatrixI {
    int rows = 0;
    int cols = 0;
    vector<int32_t> data;

    int32_t* row_ptr(int r) { return data.data() + static_cast<size_t>(r) * cols; }
    const int32_t* row_ptr(int r) const { return data.data() + static_cast<size_t>(r) * cols; }
};

template <typename T>
class SafeQueue {
private:
    queue<T> q_;
    mutex m_;
    condition_variable cv_;

public:
    void push(T item) {
        {
            lock_guard<mutex> lk(m_);
            q_.push(std::move(item));
        }
        cv_.notify_one();
    }

    T pop() {
        unique_lock<mutex> lk(m_);
        cv_.wait(lk, [this] { return !q_.empty(); });
        T v = std::move(q_.front());
        q_.pop();
        return v;
    }
};

struct Config {
    string stage = "all";
    string dataset_dir = "/home/achakroborti1/ann-benchmark/forked_RaBitQ/RaBitQ/data/cifar60k";
    string output_dir = "outputs/harmony_cpp";
    int topk = 10;
    int nq = 20;
    int seed = 42;
    int num_workers = 6;
    double alpha = 1e-6;
    double comm_weight = 1.0;
    int prewarm_size = 256;
    int nprobe = 2;
    bool enable_pruning = false;
    vector<double> alpha_candidates;
    vector<pair<int, int>> plans = {{6,1}, {3,2}, {2,3}, {1,6}};
};

struct QueryMessage {
    int query_id = -1;
    bool stop = false;
    vector<float> query;
    vector<int> candidate_ids;
    vector<float> partial_dists;
    float threshold = numeric_limits<float>::infinity();
    bool enable_pruning = false;
    vector<int> route;
    int route_pos = 0;
    double comp_cost = 0.0;
    double comm_bytes = 0.0;
};

struct QueryResult {
    int query_id = -1;
    vector<pair<int, float>> topk_pairs;
    double comp_cost = 0.0;
    double comm_bytes = 0.0;
};

struct PlanMetrics {
    string plan;
    int dim_parts = 0;
    int vec_parts = 0;
    double total_comp = 0.0;
    double total_comm = 0.0;
    double imbalance = 0.0;
    double total_cost = 0.0;
    double qps = 0.0;
    double recall_at_10 = 0.0;
    double wall_time_sec = 0.0;
    double overall_node_throughput = 0.0;
    vector<double> node_comp_load;
    vector<double> node_throughput;
    vector<double> query_comp_cost;
    vector<double> query_comm_cost;
    vector<double> query_recall_at_k;
    double alpha_used = 0.0;
    string alpha_profile = "fixed";
};

struct MachineLayout {
    int node_id = -1;
    int vec_part = -1;
    int dim_part = -1;
    int dim_start = 0;
    int dim_end = 0;
};

struct BestPlan {
    string plan;
    int dim_parts = 0;
    int vec_parts = 0;
    double alpha_used = 0.0;
    string alpha_profile = "fixed";
};

static void require(bool cond, const string& msg) {
    if (!cond) throw runtime_error(msg);
}

static MatrixF read_fvecs(const fs::path& p) {
    ifstream in(p, ios::binary);
    require(in.good(), "cannot open fvecs: " + p.string());

    int32_t dim = 0;
    in.read(reinterpret_cast<char*>(&dim), sizeof(int32_t));
    require(in.good(), "failed to read header: " + p.string());
    require(dim > 0, "invalid dim in fvecs: " + p.string());

    in.seekg(0, ios::end);
    const streamoff bytes = in.tellg();
    const int64_t stride = static_cast<int64_t>(dim + 1) * sizeof(int32_t);
    require(bytes % stride == 0, "corrupt fvecs size: " + p.string());
    const int rows = static_cast<int>(bytes / stride);
    in.seekg(0, ios::beg);

    MatrixF m;
    m.rows = rows;
    m.cols = dim;
    m.data.resize(static_cast<size_t>(rows) * dim);

    vector<int32_t> row_int(static_cast<size_t>(dim) + 1);
    for (int r = 0; r < rows; ++r) {
        in.read(reinterpret_cast<char*>(row_int.data()), stride);
        require(in.good(), "failed while reading fvecs row: " + p.string());
        require(row_int[0] == dim, "inconsistent row dim in fvecs: " + p.string());
        float* dst = m.row_ptr(r);
        const float* src = reinterpret_cast<const float*>(row_int.data() + 1);
        for (int c = 0; c < dim; ++c) dst[c] = src[c];
    }
    return m;
}

static MatrixI read_ivecs(const fs::path& p) {
    ifstream in(p, ios::binary);
    require(in.good(), "cannot open ivecs: " + p.string());

    int32_t dim = 0;
    in.read(reinterpret_cast<char*>(&dim), sizeof(int32_t));
    require(in.good(), "failed to read header: " + p.string());
    require(dim > 0, "invalid dim in ivecs: " + p.string());

    in.seekg(0, ios::end);
    const streamoff bytes = in.tellg();
    const int64_t stride = static_cast<int64_t>(dim + 1) * sizeof(int32_t);
    require(bytes % stride == 0, "corrupt ivecs size: " + p.string());
    const int rows = static_cast<int>(bytes / stride);
    in.seekg(0, ios::beg);

    MatrixI m;
    m.rows = rows;
    m.cols = dim;
    m.data.resize(static_cast<size_t>(rows) * dim);

    vector<int32_t> row(static_cast<size_t>(dim) + 1);
    for (int r = 0; r < rows; ++r) {
        in.read(reinterpret_cast<char*>(row.data()), stride);
        require(in.good(), "failed while reading ivecs row: " + p.string());
        require(row[0] == dim, "inconsistent row dim in ivecs: " + p.string());
        int32_t* dst = m.row_ptr(r);
        for (int c = 0; c < dim; ++c) dst[c] = row[c + 1];
    }
    return m;
}

static vector<pair<int,int>> split_ranges(int total, int parts) {
    vector<pair<int,int>> out;
    out.reserve(parts);
    int base = total / parts;
    int rem = total % parts;
    int start = 0;
    for (int i = 0; i < parts; ++i) {
        int w = base + (i < rem ? 1 : 0);
        int end = start + w;
        out.push_back({start, end});
        start = end;
    }
    return out;
}

static float l2_sq(const float* a, const float* b, int dim) {
    float s = 0.0f;
    for (int i = 0; i < dim; ++i) {
        float d = a[i] - b[i];
        s += d * d;
    }
    return s;
}

static vector<int> random_unique_indices(int n, int k, int seed) {
    vector<int> ids(n);
    iota(ids.begin(), ids.end(), 0);
    mt19937 rng(seed);
    shuffle(ids.begin(), ids.end(), rng);
    ids.resize(k);
    return ids;
}

static vector<int> topk_exact_for_query(const MatrixF& base, const vector<float>& q, int topk) {
    vector<pair<float,int>> dist;
    dist.reserve(base.rows);
    for (int i = 0; i < base.rows; ++i) {
        float d = l2_sq(base.row_ptr(i), q.data(), base.cols);
        dist.push_back({d, i});
    }
    int k = min(topk, static_cast<int>(dist.size()));
    if (k == 0) return {};
    nth_element(dist.begin(), dist.begin() + (k - 1), dist.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
    dist.resize(k);
    sort(dist.begin(), dist.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

    vector<int> out;
    out.reserve(k);
    for (const auto& x : dist) out.push_back(x.second);
    return out;
}

static void save_queries_bin(const fs::path& p, const vector<vector<float>>& queries) {
    ofstream out(p, ios::binary);
    require(out.good(), "cannot write queries: " + p.string());
    int32_t rows = static_cast<int32_t>(queries.size());
    int32_t cols = rows > 0 ? static_cast<int32_t>(queries[0].size()) : 0;
    out.write(reinterpret_cast<const char*>(&rows), sizeof(int32_t));
    out.write(reinterpret_cast<const char*>(&cols), sizeof(int32_t));
    for (const auto& q : queries) {
        out.write(reinterpret_cast<const char*>(q.data()), static_cast<streamsize>(q.size() * sizeof(float)));
    }
}

static vector<vector<float>> load_queries_bin(const fs::path& p) {
    ifstream in(p, ios::binary);
    require(in.good(), "cannot read queries: " + p.string());
    int32_t rows = 0, cols = 0;
    in.read(reinterpret_cast<char*>(&rows), sizeof(int32_t));
    in.read(reinterpret_cast<char*>(&cols), sizeof(int32_t));
    require(rows >= 0 && cols >= 0, "corrupt queries header");
    vector<vector<float>> q(rows, vector<float>(cols));
    for (int i = 0; i < rows; ++i) {
        in.read(reinterpret_cast<char*>(q[i].data()), static_cast<streamsize>(cols * sizeof(float)));
        require(in.good(), "corrupt queries file");
    }
    return q;
}

static void save_gt_bin(const fs::path& p, const vector<vector<int>>& gt) {
    ofstream out(p, ios::binary);
    require(out.good(), "cannot write gt: " + p.string());
    int32_t rows = static_cast<int32_t>(gt.size());
    int32_t cols = rows > 0 ? static_cast<int32_t>(gt[0].size()) : 0;
    out.write(reinterpret_cast<const char*>(&rows), sizeof(int32_t));
    out.write(reinterpret_cast<const char*>(&cols), sizeof(int32_t));
    for (const auto& r : gt) {
        for (int v : r) {
            int32_t x = static_cast<int32_t>(v);
            out.write(reinterpret_cast<const char*>(&x), sizeof(int32_t));
        }
    }
}

static vector<vector<int>> load_gt_bin(const fs::path& p) {
    ifstream in(p, ios::binary);
    require(in.good(), "cannot read gt: " + p.string());
    int32_t rows = 0, cols = 0;
    in.read(reinterpret_cast<char*>(&rows), sizeof(int32_t));
    in.read(reinterpret_cast<char*>(&cols), sizeof(int32_t));
    require(rows >= 0 && cols >= 0, "corrupt gt header");
    vector<vector<int>> gt(rows, vector<int>(cols));
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int32_t x = 0;
            in.read(reinterpret_cast<char*>(&x), sizeof(int32_t));
            require(in.good(), "corrupt gt file");
            gt[i][j] = x;
        }
    }
    return gt;
}

static void save_query_ids_txt(const fs::path& p, const vector<int>& ids) {
    ofstream out(p);
    require(out.good(), "cannot write query ids: " + p.string());
    for (int x : ids) out << x << "\n";
}

static void write_prepare_meta_json(const fs::path& p, const Config& cfg,
                                    const MatrixF& base,
                                    const MatrixF& all_q,
                                    const MatrixF& centroids,
                                    const MatrixI& cluster_ids) {
    ofstream out(p);
    require(out.good(), "cannot write prepare meta: " + p.string());
    out << "{\n";
    out << "  \"dataset_dir\": \"" << cfg.dataset_dir << "\",\n";
    out << "  \"base_shape\": [" << base.rows << ", " << base.cols << "],\n";
    out << "  \"all_queries_shape\": [" << all_q.rows << ", " << all_q.cols << "],\n";
    out << "  \"centroids_shape\": [" << centroids.rows << ", " << centroids.cols << "],\n";
    out << "  \"cluster_ids_shape\": [" << cluster_ids.rows << ", " << cluster_ids.cols << "],\n";
    out << "  \"nq\": " << cfg.nq << ",\n";
    out << "  \"topk\": " << cfg.topk << ",\n";
    out << "  \"seed\": " << cfg.seed << "\n";
    out << "}\n";
}

static vector<int> build_centroid_to_vec_part_equal_split(int centroid_count, int vec_parts) {
    auto ranges = split_ranges(centroid_count, vec_parts);
    vector<int> c2v(centroid_count, 0);
    for (int v = 0; v < vec_parts; ++v) {
        for (int c = ranges[v].first; c < ranges[v].second; ++c) {
            c2v[c] = v;
        }
    }
    return c2v;
}

static vector<int> assign_query_vec_part(const vector<vector<float>>& queries,
                                         const MatrixF& centroids,
                                         const vector<int>& centroid_to_vec_part) {
    vector<int> out(queries.size(), 0);
    for (size_t qi = 0; qi < queries.size(); ++qi) {
        float best = numeric_limits<float>::infinity();
        int best_id = 0;
        for (int c = 0; c < centroids.rows; ++c) {
            float d = l2_sq(queries[qi].data(), centroids.row_ptr(c), centroids.cols);
            if (d < best) {
                best = d;
                best_id = c;
            }
        }
        out[qi] = centroid_to_vec_part[best_id];
    }
    return out;
}

static vector<vector<float>> compute_query_centroid_distances(const vector<vector<float>>& queries,
                                                              const MatrixF& centroids) {
    vector<vector<float>> out(queries.size(), vector<float>(centroids.rows, 0.0f));
    for (size_t qi = 0; qi < queries.size(); ++qi) {
        for (int c = 0; c < centroids.rows; ++c) {
            out[qi][c] = l2_sq(queries[qi].data(), centroids.row_ptr(c), centroids.cols);
        }
    }
    return out;
}

static vector<int> select_probe_vec_parts(const vector<float>& q2c_row,
                                          const vector<int>& centroid_to_vec_part,
                                          int nprobe,
                                          int vec_parts) {
    vector<int> cids(q2c_row.size());
    iota(cids.begin(), cids.end(), 0);
    sort(cids.begin(), cids.end(), [&](int a, int b) { return q2c_row[a] < q2c_row[b]; });

    vector<int> probes;
    probes.reserve(min(nprobe, vec_parts));
    vector<char> seen(vec_parts, 0);

    for (int cid : cids) {
        int vp = centroid_to_vec_part[cid];
        if (!seen[vp]) {
            seen[vp] = 1;
            probes.push_back(vp);
            if (static_cast<int>(probes.size()) >= nprobe) break;
        }
    }
    for (int vp = 0; vp < vec_parts && static_cast<int>(probes.size()) < nprobe; ++vp) {
        if (!seen[vp]) probes.push_back(vp);
    }
    return probes;
}

static pair<double, string> learn_alpha_from_query_partition(const vector<int>& query_vec_part,
                                                             int vec_parts) {
    if (query_vec_part.empty() || vec_parts <= 0) return {1e-6, "medium"};
    vector<double> cnt(vec_parts, 0.0);
    for (int vp : query_vec_part) {
        if (vp >= 0 && vp < vec_parts) cnt[vp] += 1.0;
    }
    double mean = accumulate(cnt.begin(), cnt.end(), 0.0) / vec_parts;
    if (mean <= 0.0) return {1e-6, "medium"};
    double var = 0.0;
    for (double c : cnt) {
        double d = c - mean;
        var += d * d;
    }
    var /= vec_parts;
    double cv = sqrt(var) / mean;

    // Learned alpha profile based on imbalance severity:
    // small -> vector-like preference, medium -> hybrid, large -> stability.
    if (cv < 0.25) return {1e-7, "small"};
    if (cv < 0.75) return {1e-6, "medium"};
    return {1e-5, "large"};
}

static vector<vector<int>> build_base_vec_partitions(int base_size,
                                                     const MatrixI& cluster_ids,
                                                     const vector<int>& centroid_to_vec_part,
                                                     int vec_parts) {
    vector<vector<int>> parts(vec_parts);
    int known = min(base_size, cluster_ids.rows);
    for (int i = 0; i < known; ++i) {
        int cid = cluster_ids.data[static_cast<size_t>(i) * cluster_ids.cols];
        int vp = 0;
        if (cid >= 0 && cid < static_cast<int>(centroid_to_vec_part.size())) {
            vp = centroid_to_vec_part[cid];
        } else {
            vp = i % vec_parts;
        }
        parts[vp].push_back(i);
    }
    for (int i = known; i < base_size; ++i) {
        parts[i % vec_parts].push_back(i);
    }
    return parts;
}

static vector<vector<int>> build_base_centroid_partitions(int base_size,
                                                          const MatrixI& cluster_ids,
                                                          int centroid_count) {
    vector<vector<int>> parts(centroid_count);
    int known = min(base_size, cluster_ids.rows);
    for (int i = 0; i < known; ++i) {
        int cid = cluster_ids.data[static_cast<size_t>(i) * cluster_ids.cols];
        int safe_cid = (cid >= 0 && cid < centroid_count) ? cid : (i % max(1, centroid_count));
        parts[safe_cid].push_back(i);
    }
    for (int i = known; i < base_size; ++i) {
        parts[i % max(1, centroid_count)].push_back(i);
    }
    return parts;
}

/*
    For each centroid, pick one representative real vector:
    nearest base vector assigned to that centroid (fallback: global nearest).
*/
static vector<int> compute_representative_vectors_by_centroid(const MatrixF& base,
                                                              const MatrixF& centroids,
                                                              const MatrixI& cluster_ids) {
    vector<vector<int>> cluster_members(centroids.rows);

    int known = min(base.rows, cluster_ids.rows);
    for (int i = 0; i < known; ++i) {
        int cid = cluster_ids.data[static_cast<size_t>(i) * cluster_ids.cols];
        if (cid >= 0 && cid < centroids.rows) cluster_members[cid].push_back(i);
    }
    for (int i = known; i < base.rows; ++i) {
        // Stable fallback assignment for indices without explicit cluster id.
        cluster_members[i % centroids.rows].push_back(i);
    }

    vector<int> reps(centroids.rows, 0);
    for (int c = 0; c < centroids.rows; ++c) {
        float best = numeric_limits<float>::infinity();
        int best_id = 0;

        if (!cluster_members[c].empty()) {
            for (int bid : cluster_members[c]) {
                float d = l2_sq(base.row_ptr(bid), centroids.row_ptr(c), centroids.cols);
                if (d < best) {
                    best = d;
                    best_id = bid;
                }
            }
        } else {
            for (int bid = 0; bid < base.rows; ++bid) {
                float d = l2_sq(base.row_ptr(bid), centroids.row_ptr(c), centroids.cols);
                if (d < best) {
                    best = d;
                    best_id = bid;
                }
            }
        }
        reps[c] = best_id;
    }
    return reps;
}

/*
    Algorithm 1 - PrewarmHeap(Q, K):
    For each query, compute distances to representative real vectors
    (nearest vectors to centroids) and random vectors, then build
    an initial size-K max-heap. Heap top becomes q.currentThreshold.
*/
static vector<float> prewarm_heap_thresholds_per_query(const vector<vector<float>>& queries,
                                                       const MatrixF& base,
                                                       const vector<int>& representative_ids,
                                                       int topk,
                                                       int prewarm_size,
                                                       int seed) {
    vector<float> thresholds(queries.size(), numeric_limits<float>::infinity());
    if (queries.empty() || topk <= 0) return thresholds;

    const int rand_vec_count = min(base.rows, max(1, prewarm_size));
    vector<int> base_ids(base.rows);
    iota(base_ids.begin(), base_ids.end(), 0);
    mt19937 rng(seed + 97);
    shuffle(base_ids.begin(), base_ids.end(), rng);
    base_ids.resize(rand_vec_count);

    for (size_t qid = 0; qid < queries.size(); ++qid) {
        const auto& q = queries[qid];
        priority_queue<float> max_heap;

        auto heap_insert_k = [&](float dist) {
            if (static_cast<int>(max_heap.size()) < topk) {
                max_heap.push(dist);
            } else if (dist < max_heap.top()) {
                max_heap.pop();
                max_heap.push(dist);
            }
        };

        for (int rid : representative_ids) {
            heap_insert_k(l2_sq(q.data(), base.row_ptr(rid), base.cols));
        }

        for (int bid : base_ids) {
            heap_insert_k(l2_sq(q.data(), base.row_ptr(bid), base.cols));
        }

        if (!max_heap.empty()) thresholds[qid] = max_heap.top();
    }
    return thresholds;
}

static float prewarm_threshold(const MatrixF& base,
                               const vector<int>& cand,
                               const vector<float>& query,
                               int topk,
                               int prewarm_size,
                               mt19937& rng) {
    if (cand.empty()) return numeric_limits<float>::infinity();
    int m = min(prewarm_size, static_cast<int>(cand.size()));
    vector<int> sample = cand;
    shuffle(sample.begin(), sample.end(), rng);
    sample.resize(m);

    vector<float> d;
    d.reserve(m);
    for (int id : sample) {
        d.push_back(l2_sq(base.row_ptr(id), query.data(), base.cols));
    }
    if (d.empty()) return numeric_limits<float>::infinity();
    if (static_cast<int>(d.size()) <= topk) {
        return *max_element(d.begin(), d.end());
    }
    nth_element(d.begin(), d.begin() + (topk - 1), d.end());
    return d[topk - 1];
}

class Worker {
public:
    Worker(int node_id,
           int vec_part,
           int dim_part,
           int dim_start,
           int dim_end,
           int topk,
           const MatrixF* base,
           SafeQueue<QueryMessage>* in_q,
           vector<SafeQueue<QueryMessage>>* all_q,
           SafeQueue<QueryResult>* out_q,
           vector<double>* node_load,
           mutex* node_load_mtx)
        : node_id_(node_id), vec_part_(vec_part), dim_part_(dim_part),
          dim_start_(dim_start), dim_end_(dim_end), topk_(topk),
          base_(base), in_q_(in_q), all_q_(all_q), out_q_(out_q),
          node_load_(node_load), node_load_mtx_(node_load_mtx) {}

    void start() { th_ = thread(&Worker::run, this); }
    void join() { if (th_.joinable()) th_.join(); }

private:
    int node_id_;
    int vec_part_;
    int dim_part_;
    int dim_start_;
    int dim_end_;
    int topk_;
    const MatrixF* base_;
    SafeQueue<QueryMessage>* in_q_;
    vector<SafeQueue<QueryMessage>>* all_q_;
    SafeQueue<QueryResult>* out_q_;
    vector<double>* node_load_;
    mutex* node_load_mtx_;
    thread th_;

    void run() {
        while (true) {
            QueryMessage msg = in_q_->pop();
            if (msg.stop) break;

            process(msg);
            msg.route_pos++;
            if (msg.route_pos >= static_cast<int>(msg.route.size())) {
                QueryResult r;
                r.query_id = msg.query_id;
                r.comp_cost = msg.comp_cost;
                r.comm_bytes = msg.comm_bytes;
                r.topk_pairs = finalize(msg);
                out_q_->push(std::move(r));
            } else {
                int nxt = msg.route[msg.route_pos];
                msg.comm_bytes += static_cast<double>(msg.candidate_ids.size()) * 8.0;
                (*all_q_)[nxt].push(std::move(msg));
            }
        }
    }

    void process(QueryMessage& msg) {
        if (msg.candidate_ids.empty()) return;

        const int local_dim = dim_end_ - dim_start_;
        for (size_t i = 0; i < msg.candidate_ids.size(); ++i) {
            int bid = msg.candidate_ids[i];
            const float* b = base_->row_ptr(bid) + dim_start_;
            const float* q = msg.query.data() + dim_start_;
            float s = 0.0f;
            for (int d = 0; d < local_dim; ++d) {
                float diff = b[d] - q[d];
                s += diff * diff;
            }
            msg.partial_dists[i] += s;
        }

        double comp_here = static_cast<double>(msg.candidate_ids.size()) * local_dim;
        msg.comp_cost += comp_here;
        {
            lock_guard<mutex> lk(*node_load_mtx_);
            (*node_load_)[node_id_] += comp_here;
        }

        if (msg.enable_pruning && isfinite(msg.threshold)) {
            vector<int> keep_ids;
            vector<float> keep_dist;
            keep_ids.reserve(msg.candidate_ids.size());
            keep_dist.reserve(msg.partial_dists.size());
            for (size_t i = 0; i < msg.candidate_ids.size(); ++i) {
                if (msg.partial_dists[i] <= msg.threshold) {
                    keep_ids.push_back(msg.candidate_ids[i]);
                    keep_dist.push_back(msg.partial_dists[i]);
                }
            }
            msg.candidate_ids.swap(keep_ids);
            msg.partial_dists.swap(keep_dist);
        }
    }

    vector<pair<int, float>> finalize(const QueryMessage& msg) {
        if (msg.candidate_ids.empty()) return {};
        vector<pair<float,int>> pairs;
        pairs.reserve(msg.candidate_ids.size());
        for (size_t i = 0; i < msg.candidate_ids.size(); ++i) {
            pairs.push_back({msg.partial_dists[i], msg.candidate_ids[i]});
        }
        int k = min(topk_, static_cast<int>(pairs.size()));
        if (k == 0) return {};
        nth_element(pairs.begin(), pairs.begin() + (k - 1), pairs.end(),
                    [](const auto& a, const auto& b) { return a.first < b.first; });
        pairs.resize(k);
        sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

        vector<pair<int, float>> out;
        out.reserve(k);
        for (const auto& p : pairs) out.push_back({p.second, p.first});
        return out;
    }
};

static double compute_recall_at_k(const vector<QueryResult>& results,
                                  const vector<vector<int>>& gt,
                                  int k) {
    double hit = 0.0;
    double total = 0.0;
    for (const auto& r : results) {
        unordered_set<int> g(gt[r.query_id].begin(), gt[r.query_id].end());
        int local = 0;
        for (const auto& kv : r.topk_pairs) {
            int id = kv.first;
            if (g.find(id) != g.end()) local++;
        }
        hit += local;
        total += k;
    }
    return total > 0.0 ? hit / total : 0.0;
}

static PlanMetrics run_plan(const string& plan_name,
                            const MatrixF& base,
                            const MatrixF& centroids,
                            const MatrixI& cluster_ids,
                            const vector<vector<float>>& queries,
                            const vector<vector<int>>& gt_topk,
                            const vector<int>& query_vec_part,
                            const vector<vector<int>>& base_vec_parts,
                            int dim_parts,
                            int vec_parts,
                            int topk,
                            double alpha,
                            const string& alpha_profile,
                            double comm_weight,
                            int prewarm_size,
                            int nprobe,
                            bool enable_pruning,
                            int seed) {
    int n_workers = dim_parts * vec_parts;
    auto dim_ranges = split_ranges(base.cols, dim_parts);
    auto representative_ids = compute_representative_vectors_by_centroid(base, centroids, cluster_ids);
    auto base_centroid_parts = build_base_centroid_partitions(base.rows, cluster_ids, centroids.rows);

    vector<SafeQueue<QueryMessage>> worker_queues(n_workers);
    SafeQueue<QueryResult> result_queue;

    vector<double> node_comp_load(n_workers, 0.0);
    mutex node_load_mtx;

    vector<unique_ptr<Worker>> workers;
    workers.reserve(n_workers);
    vector<MachineLayout> master_layout;
    master_layout.reserve(n_workers);

    for (int v = 0; v < vec_parts; ++v) {
        for (int d = 0; d < dim_parts; ++d) {
            int node_id = v * dim_parts + d;
            master_layout.push_back({node_id, v, d, dim_ranges[d].first, dim_ranges[d].second});
            workers.push_back(make_unique<Worker>(
                node_id,
                v,
                d,
                dim_ranges[d].first,
                dim_ranges[d].second,
                topk,
                &base,
                &worker_queues[node_id],
                &worker_queues,
                &result_queue,
                &node_comp_load,
                &node_load_mtx
            ));
        }
    }

    for (auto& w : workers) w->start();

    const vector<float> init_thresholds = prewarm_heap_thresholds_per_query(
        queries, base, representative_ids, topk, prewarm_size, seed);
    const auto q2c_dists = compute_query_centroid_distances(queries, centroids);
    const auto centroid_to_vec_part = build_centroid_to_vec_part_equal_split(centroids.rows, vec_parts);

    auto wall_start = chrono::steady_clock::now();

    size_t total_msgs = 0;
    for (size_t qid = 0; qid < queries.size(); ++qid) {
        const int probe_centroids = min(max(1, nprobe), centroids.rows);
        vector<int> cids(centroids.rows);
        iota(cids.begin(), cids.end(), 0);
        partial_sort(
            cids.begin(),
            cids.begin() + probe_centroids,
            cids.end(),
            [&](int a, int b) { return q2c_dists[qid][a] < q2c_dists[qid][b]; }
        );

        vector<vector<int>> cand_by_vp(vec_parts);
        for (int i = 0; i < probe_centroids; ++i) {
            int cid = cids[i];
            int vp = centroid_to_vec_part[cid];
            auto& dst = cand_by_vp[vp];
            const auto& src = base_centroid_parts[cid];
            dst.insert(dst.end(), src.begin(), src.end());
        }

        for (int vp = 0; vp < vec_parts; ++vp) {
            vector<int> cand = std::move(cand_by_vp[vp]);
            if (cand.empty()) continue;
            total_msgs += 1;
            vector<float> partial(cand.size(), 0.0f);
            vector<int> route;
            route.reserve(dim_parts);
            for (int d = 0; d < dim_parts; ++d) {
                route.push_back(vp * dim_parts + d);
            }

            QueryMessage msg;
            msg.query_id = qid;
            msg.query = queries[qid];
            msg.candidate_ids = std::move(cand);
            msg.partial_dists = std::move(partial);
            msg.threshold = enable_pruning ? init_thresholds[qid] : numeric_limits<float>::infinity();
            msg.enable_pruning = enable_pruning;
            msg.route = std::move(route);
            msg.route_pos = 0;

            worker_queues[msg.route[0]].push(std::move(msg));
        }
    }

    vector<QueryResult> raw_results;
    raw_results.reserve(total_msgs);
    for (size_t i = 0; i < total_msgs; ++i) {
        raw_results.push_back(result_queue.pop());
    }

    vector<QueryResult> merged(queries.size());
    for (size_t qid = 0; qid < queries.size(); ++qid) {
        merged[qid].query_id = static_cast<int>(qid);
    }
    for (const auto& r : raw_results) {
        auto& dst = merged[r.query_id];
        dst.comp_cost += r.comp_cost;
        dst.comm_bytes += r.comm_bytes;
        dst.topk_pairs.insert(dst.topk_pairs.end(), r.topk_pairs.begin(), r.topk_pairs.end());
    }
    for (auto& r : merged) {
        if (r.topk_pairs.empty()) continue;
        sort(r.topk_pairs.begin(), r.topk_pairs.end(),
             [](const auto& a, const auto& b) { return a.second < b.second; });
        vector<pair<int, float>> dedup;
        dedup.reserve(r.topk_pairs.size());
        unordered_set<int> seen;
        for (const auto& kv : r.topk_pairs) {
            if (seen.insert(kv.first).second) dedup.push_back(kv);
            if (static_cast<int>(dedup.size()) >= topk) break;
        }
        r.topk_pairs.swap(dedup);
    }

    auto wall_end = chrono::steady_clock::now();
    double sec = chrono::duration<double>(wall_end - wall_start).count();
    double qps = queries.empty() ? 0.0 : queries.size() / max(1e-9, sec);

    for (int i = 0; i < n_workers; ++i) {
        QueryMessage stop;
        stop.stop = true;
        worker_queues[i].push(std::move(stop));
    }
    for (auto& w : workers) w->join();

    double total_comp = 0.0;
    double total_comm_bytes = 0.0;
    for (const auto& r : merged) {
        total_comp += r.comp_cost;
        total_comm_bytes += r.comm_bytes;
    }

    double mean_load = accumulate(node_comp_load.begin(), node_comp_load.end(), 0.0) / n_workers;
    double imbalance = 0.0;
    for (double l : node_comp_load) {
        double d = l - mean_load;
        imbalance += d * d;
    }
    imbalance /= n_workers;

    double total_comm = total_comm_bytes * comm_weight;
    double total_query_cost = total_comp + total_comm;
    double total_cost = total_query_cost + alpha * imbalance;

    PlanMetrics m;
    m.plan = plan_name;
    m.dim_parts = dim_parts;
    m.vec_parts = vec_parts;
    m.total_comp = total_comp;
    m.total_comm = total_comm;
    m.imbalance = imbalance;
    m.total_cost = total_cost;
    m.qps = qps;
    m.wall_time_sec = sec;
    m.recall_at_10 = compute_recall_at_k(merged, gt_topk, topk);
    m.node_comp_load = std::move(node_comp_load);
    m.node_throughput.resize(m.node_comp_load.size(), 0.0);
    for (size_t i = 0; i < m.node_comp_load.size(); ++i) {
        m.node_throughput[i] = m.node_comp_load[i] / max(1e-9, sec);
    }
    m.overall_node_throughput = accumulate(m.node_throughput.begin(), m.node_throughput.end(), 0.0);
    m.query_comp_cost.resize(merged.size(), 0.0);
    m.query_comm_cost.resize(merged.size(), 0.0);
    m.query_recall_at_k.resize(merged.size(), 0.0);
    for (size_t qid = 0; qid < merged.size(); ++qid) {
        m.query_comp_cost[qid] = merged[qid].comp_cost;
        m.query_comm_cost[qid] = merged[qid].comm_bytes * comm_weight;
        unordered_set<int> g(gt_topk[qid].begin(), gt_topk[qid].end());
        int hit = 0;
        for (const auto& kv : merged[qid].topk_pairs) {
            if (g.find(kv.first) != g.end()) hit++;
        }
        m.query_recall_at_k[qid] = static_cast<double>(hit) / max(1, topk);
    }
    m.alpha_used = alpha;
    m.alpha_profile = alpha_profile;
    return m;
}

static void write_node_load_json(const fs::path& p, const PlanMetrics& m) {
    ofstream out(p);
    require(out.good(), "cannot write node load: " + p.string());
    out << "{\n";
    out << "  \"plan\": \"" << m.plan << "\",\n";
    out << "  \"node_comp_load\": {\n";
    for (size_t i = 0; i < m.node_comp_load.size(); ++i) {
        out << "    \"" << i << "\": " << fixed << setprecision(6) << m.node_comp_load[i];
        if (i + 1 < m.node_comp_load.size()) out << ",";
        out << "\n";
    }
    out << "  }\n";
    out << "}\n";
}

static void write_machine_layout_csv(const fs::path& p, int dim_parts, int vec_parts, int dim_total) {
    auto dim_ranges = split_ranges(dim_total, dim_parts);
    ofstream out(p);
    require(out.good(), "cannot write machine layout csv: " + p.string());
    out << "node_id,machine,vec_part,dim_part,dim_start,dim_end,mapping\n";
    for (int v = 0; v < vec_parts; ++v) {
        for (int d = 0; d < dim_parts; ++d) {
            int node_id = v * dim_parts + d;
            out << node_id << ","
                << "M" << (node_id + 1) << ","
                << v << ","
                << d << ","
                << dim_ranges[d].first << ","
                << dim_ranges[d].second << ","
                << "V" << (v + 1) << "*D" << (d + 1) << "\n";
        }
    }
}

static void write_query_centroid_distance_map_csv(const fs::path& p,
                                                  const vector<vector<float>>& q2c_dists,
                                                  const vector<int>& centroid_to_vec_part) {
    ofstream out(p);
    require(out.good(), "cannot write query-centroid map csv: " + p.string());
    out << "query_id,centroid_id,l2_distance,vec_part\n";
    for (size_t qid = 0; qid < q2c_dists.size(); ++qid) {
        const auto& row = q2c_dists[qid];
        for (size_t cid = 0; cid < row.size(); ++cid) {
            out << qid << ","
                << cid << ","
                << fixed << setprecision(6) << row[cid] << ","
                << centroid_to_vec_part[cid] << "\n";
        }
    }
}

static void write_master_mapping_json(const fs::path& p,
                                      int dim_parts,
                                      int vec_parts,
                                      int dim_total,
                                      const vector<int>& representative_ids) {
    auto dim_ranges = split_ranges(dim_total, dim_parts);
    ofstream out(p);
    require(out.good(), "cannot write master mapping json: " + p.string());

    out << "{\n";
    out << "  \"dim_parts\": " << dim_parts << ",\n";
    out << "  \"vec_parts\": " << vec_parts << ",\n";
    out << "  \"dimension_total\": " << dim_total << ",\n";

    out << "  \"dimension_ranges\": [\n";
    for (int d = 0; d < dim_parts; ++d) {
        out << "    {\"dim_part\": " << d
            << ", \"dim_start\": " << dim_ranges[d].first
            << ", \"dim_end\": " << dim_ranges[d].second << "}";
        if (d + 1 < dim_parts) out << ",";
        out << "\n";
    }
    out << "  ],\n";

    out << "  \"representative_vector_by_centroid\": [\n";
    for (size_t c = 0; c < representative_ids.size(); ++c) {
        out << "    {\"centroid_id\": " << c
            << ", \"representative_vector_id\": " << representative_ids[c] << "}";
        if (c + 1 < representative_ids.size()) out << ",";
        out << "\n";
    }
    out << "  ],\n";

    out << "  \"node_mappings\": [\n";
    for (int v = 0; v < vec_parts; ++v) {
        for (int d = 0; d < dim_parts; ++d) {
            int node_id = v * dim_parts + d;
            out << "    {\"node_id\": " << node_id
                << ", \"machine\": \"M" << (node_id + 1) << "\""
                << ", \"vec_part\": " << v
                << ", \"dim_part\": " << d
                << ", \"mapping\": \"V" << (v + 1) << "*D" << (d + 1) << "\"}";
            if (!(v == vec_parts - 1 && d == dim_parts - 1)) out << ",";
            out << "\n";
        }
    }
    out << "  ],\n";

    out << "  \"vec_part_to_nodes\": {\n";
    for (int v = 0; v < vec_parts; ++v) {
        out << "    \"" << v << "\": [";
        for (int d = 0; d < dim_parts; ++d) {
            int node_id = v * dim_parts + d;
            out << node_id;
            if (d + 1 < dim_parts) out << ", ";
        }
        out << "]";
        if (v + 1 < vec_parts) out << ",";
        out << "\n";
    }
    out << "  },\n";

    out << "  \"dim_part_to_nodes\": {\n";
    for (int d = 0; d < dim_parts; ++d) {
        out << "    \"" << d << "\": [";
        for (int v = 0; v < vec_parts; ++v) {
            int node_id = v * dim_parts + d;
            out << node_id;
            if (v + 1 < vec_parts) out << ", ";
        }
        out << "]";
        if (d + 1 < dim_parts) out << ",";
        out << "\n";
    }
    out << "  }\n";
    out << "}\n";
}

static void write_node_load_csv(const fs::path& p, const PlanMetrics& m) {
    ofstream out(p);
    require(out.good(), "cannot write node load csv: " + p.string());
    out << "node_id,comp_load\n";
    for (size_t i = 0; i < m.node_comp_load.size(); ++i) {
        out << i << "," << fixed << setprecision(6) << m.node_comp_load[i] << "\n";
    }
}

static void write_node_throughput_csv(const fs::path& p, const PlanMetrics& m) {
    ofstream out(p);
    require(out.good(), "cannot write node throughput csv: " + p.string());
    out << "node_id,comp_load,node_throughput_comp_per_sec\n";
    for (size_t i = 0; i < m.node_comp_load.size(); ++i) {
        double thr = (i < m.node_throughput.size()) ? m.node_throughput[i] : 0.0;
        out << i << ","
            << fixed << setprecision(6) << m.node_comp_load[i] << ","
            << thr << "\n";
    }
}

static void write_per_query_metrics_csv(const fs::path& p, const PlanMetrics& m) {
    ofstream out(p);
    require(out.good(), "cannot write per-query metrics csv: " + p.string());
    out << "query_id,comp_cost,comm_cost,query_cost,recall_at_k,plan_imbalance,plan_total_cost\n";
    for (size_t i = 0; i < m.query_comp_cost.size(); ++i) {
        double comp = m.query_comp_cost[i];
        double comm = (i < m.query_comm_cost.size()) ? m.query_comm_cost[i] : 0.0;
        double rec = (i < m.query_recall_at_k.size()) ? m.query_recall_at_k[i] : 0.0;
        out << i << ","
            << fixed << setprecision(6) << comp << ","
            << comm << ","
            << (comp + comm) << ","
            << rec << ","
            << m.imbalance << ","
            << m.total_cost << "\n";
    }
}

static void write_plan_results_csv(const fs::path& p, const vector<PlanMetrics>& rows) {
    ofstream out(p);
    require(out.good(), "cannot write csv: " + p.string());
    out << "plan,dim_parts,vec_parts,alpha_used,alpha_profile,total_comp,total_comm,imbalance,total_cost,qps,recall_at_10\n";
    for (const auto& r : rows) {
        out << r.plan << ","
            << r.dim_parts << ","
            << r.vec_parts << ","
            << scientific << setprecision(6) << r.alpha_used << ","
            << r.alpha_profile << ","
            << fixed << setprecision(6)
            << r.total_comp << ","
            << r.total_comm << ","
            << r.imbalance << ","
            << r.total_cost << ","
            << r.qps << ","
            << r.recall_at_10 << "\n";
    }
}

static void write_best_plan_json(const fs::path& p, const PlanMetrics& b) {
    ofstream out(p);
    require(out.good(), "cannot write best plan: " + p.string());
    out << "{\n";
    out << "  \"plan\": \"" << b.plan << "\",\n";
    out << "  \"dim_parts\": " << b.dim_parts << ",\n";
    out << "  \"vec_parts\": " << b.vec_parts << ",\n";
    out << "  \"alpha_used\": " << b.alpha_used << ",\n";
    out << "  \"alpha_profile\": \"" << b.alpha_profile << "\",\n";
    out << "  \"total_comp\": " << fixed << setprecision(6) << b.total_comp << ",\n";
    out << "  \"total_comm\": " << b.total_comm << ",\n";
    out << "  \"imbalance\": " << b.imbalance << ",\n";
    out << "  \"total_cost\": " << b.total_cost << ",\n";
    out << "  \"qps\": " << b.qps << ",\n";
    out << "  \"recall_at_10\": " << b.recall_at_10 << "\n";
    out << "}\n";
}

static BestPlan read_best_plan_json(const fs::path& p) {
    ifstream in(p);
    require(in.good(), "cannot open best plan: " + p.string());
    string txt((istreambuf_iterator<char>(in)), istreambuf_iterator<char>());

    BestPlan b;
    smatch m;
    regex plan_re("\\\"plan\\\"\\s*:\\s*\\\"([^\\\"]+)\\\"");
    regex d_re("\\\"dim_parts\\\"\\s*:\\s*([0-9]+)");
    regex v_re("\\\"vec_parts\\\"\\s*:\\s*([0-9]+)");
    regex a_re("\\\"alpha_used\\\"\\s*:\\s*([0-9eE+\\.-]+)");
    regex ap_re("\\\"alpha_profile\\\"\\s*:\\s*\\\"([^\\\"]+)\\\"");

    require(regex_search(txt, m, plan_re), "failed to parse plan field from best_plan.json");
    b.plan = m[1];
    require(regex_search(txt, m, d_re), "failed to parse dim_parts field from best_plan.json");
    b.dim_parts = stoi(m[1]);
    require(regex_search(txt, m, v_re), "failed to parse vec_parts field from best_plan.json");
    b.vec_parts = stoi(m[1]);
    if (regex_search(txt, m, a_re)) b.alpha_used = stod(m[1]);
    if (regex_search(txt, m, ap_re)) b.alpha_profile = m[1];
    return b;
}

static void write_final_metrics_json(const fs::path& p, const PlanMetrics& m) {
    ofstream out(p);
    require(out.good(), "cannot write final metrics: " + p.string());
    out << "{\n";
    out << "  \"plan\": \"" << m.plan << "\",\n";
    out << "  \"dim_parts\": " << m.dim_parts << ",\n";
    out << "  \"vec_parts\": " << m.vec_parts << ",\n";
    out << "  \"qps\": " << fixed << setprecision(6) << m.qps << ",\n";
    out << "  \"recall_at_10\": " << m.recall_at_10 << ",\n";
    out << "  \"alpha_used\": " << m.alpha_used << ",\n";
    out << "  \"alpha_profile\": \"" << m.alpha_profile << "\",\n";
    out << "  \"wall_time_sec\": " << m.wall_time_sec << ",\n";
    out << "  \"overall_node_throughput\": " << m.overall_node_throughput << ",\n";
    out << "  \"total_cost\": " << m.total_cost << ",\n";
    out << "  \"total_comp\": " << m.total_comp << ",\n";
    out << "  \"total_comm\": " << m.total_comm << ",\n";
    out << "  \"imbalance\": " << m.imbalance << "\n";
    out << "}\n";
}

static pair<int,int> parse_plan_token(const string& s) {
    string x = s;
    auto pos = x.find('x');
    if (pos == string::npos) throw runtime_error("invalid plan token: " + s);
    int d = stoi(x.substr(0, pos));
    int v = stoi(x.substr(pos + 1));
    require(d > 0 && v > 0, "invalid non-positive plan: " + s);
    return {d, v};
}

static vector<double> parse_alpha_candidates_csv(const string& s) {
    vector<double> out;
    string token;
    stringstream ss(s);
    while (getline(ss, token, ',')) {
        if (token.empty()) continue;
        out.push_back(stod(token));
    }
    return out;
}

static pair<double, string> alpha_from_partition_shape(int dim_parts, int vec_parts) {
    // User-defined policy:
    // - pure vector-level split (D1, V>1): alpha = 10
    // - pure dimension-level split (V1, D>1): alpha = 0
    // - vector-leaning hybrid: alpha = 7
    // - dimension-leaning hybrid: alpha = 4
    // - equal hybrid: alpha = 5
    if (dim_parts == 1 && vec_parts > 1) return {10.0, "plan_based_vector_only"};
    if (vec_parts == 1 && dim_parts > 1) return {0.0, "plan_based_dimension_only"};
    if (vec_parts > dim_parts) return {7.0, "plan_based_vector_leaning"};
    if (dim_parts > vec_parts) return {4.0, "plan_based_dimension_leaning"};
    return {5.0, "plan_based_balanced"};
}

static Config parse_args(int argc, char** argv) {
    Config c;
    if (argc >= 2) {
        string s = argv[1];
        if (s == "prepare" || s == "evaluate" || s == "final" || s == "all") {
            c.stage = s;
        }
    }

    for (int i = 2; i < argc; ++i) {
        string a = argv[i];
        auto need = [&](const string& k) {
            require(i + 1 < argc, "missing value for " + k);
            return string(argv[++i]);
        };

        if (a == "--dataset-dir") c.dataset_dir = need(a);
        else if (a == "--output-dir") c.output_dir = need(a);
        else if (a == "--topk") c.topk = stoi(need(a));
        else if (a == "--nq") c.nq = stoi(need(a));
        else if (a == "--seed") c.seed = stoi(need(a));
        else if (a == "--num-workers") c.num_workers = stoi(need(a));
        else if (a == "--alpha") c.alpha = stod(need(a));
        else if (a == "--comm-weight") c.comm_weight = stod(need(a));
        else if (a == "--prewarm-size") c.prewarm_size = stoi(need(a));
        else if (a == "--nprobe") c.nprobe = stoi(need(a));
        else if (a == "--enable-pruning") c.enable_pruning = true;
        else if (a == "--alpha-candidates") c.alpha_candidates = parse_alpha_candidates_csv(need(a));
        else if (a == "--plans") {
            c.plans.clear();
            while (i + 1 < argc) {
                string nxt = argv[i + 1];
                if (nxt.rfind("--", 0) == 0) break;
                c.plans.push_back(parse_plan_token(nxt));
                ++i;
            }
            require(!c.plans.empty(), "--plans provided but no plan tokens found");
        } else {
            throw runtime_error("unknown arg: " + a);
        }
    }

    require(c.topk > 0, "topk must be > 0");
    require(c.nq > 0, "nq must be > 0");
    return c;
}

static void stage_prepare(const Config& cfg) {
    fs::create_directories(cfg.output_dir);

    MatrixF base = read_fvecs(fs::path(cfg.dataset_dir) / "cifar60k_base.fvecs");
    MatrixF all_queries = read_fvecs(fs::path(cfg.dataset_dir) / "cifar60k_query.fvecs");
    MatrixF centroids = read_fvecs(fs::path(cfg.dataset_dir) / "cifar60k_centroid_128.fvecs");
    MatrixI cluster_ids = read_ivecs(fs::path(cfg.dataset_dir) / "cifar60k_cluster_id_128.ivecs");

    require(cfg.nq <= all_queries.rows, "nq exceeds available query count");

    vector<int> picked = random_unique_indices(all_queries.rows, cfg.nq, cfg.seed);
    vector<vector<float>> queries;
    queries.reserve(cfg.nq);
    for (int id : picked) {
        const float* src = all_queries.row_ptr(id);
        queries.emplace_back(src, src + all_queries.cols);
    }

    vector<vector<int>> gt;
    gt.reserve(cfg.nq);
    for (int i = 0; i < cfg.nq; ++i) {
        gt.push_back(topk_exact_for_query(base, queries[i], cfg.topk));
    }

    save_query_ids_txt(fs::path(cfg.output_dir) / "query_ids.txt", picked);
    save_queries_bin(fs::path(cfg.output_dir) / "queries.bin", queries);
    save_gt_bin(fs::path(cfg.output_dir) / "gt_topk.bin", gt);
    write_prepare_meta_json(fs::path(cfg.output_dir) / "prepare_meta.json", cfg, base, all_queries, centroids, cluster_ids);

    cout << "prepare done: saved queries and gt in " << cfg.output_dir << "\n";
}

static void stage_evaluate(const Config& cfg) {
    fs::create_directories(cfg.output_dir);

    MatrixF base = read_fvecs(fs::path(cfg.dataset_dir) / "cifar60k_base.fvecs");
    MatrixF centroids = read_fvecs(fs::path(cfg.dataset_dir) / "cifar60k_centroid_128.fvecs");
    MatrixI cluster_ids = read_ivecs(fs::path(cfg.dataset_dir) / "cifar60k_cluster_id_128.ivecs");

    auto queries = load_queries_bin(fs::path(cfg.output_dir) / "queries.bin");
    auto gt = load_gt_bin(fs::path(cfg.output_dir) / "gt_topk.bin");
    auto q2c_dists = compute_query_centroid_distances(queries, centroids);

    vector<PlanMetrics> rows;
    vector<tuple<string, double, double, double, double, double>> alpha_sweep_rows;
    bool has_best = false;
    PlanMetrics best;

    for (auto [dim_parts, vec_parts] : cfg.plans) {
        int workers = dim_parts * vec_parts;
        if (workers != cfg.num_workers) {
            cout << "skip plan " << dim_parts << "x" << vec_parts
                 << ": workers=" << workers << " != expected " << cfg.num_workers << "\n";
            continue;
        }
        if (centroids.rows % vec_parts != 0) {
            cout << "skip plan " << dim_parts << "x" << vec_parts
                 << ": centroid_count=" << centroids.rows
                 << " not divisible by vec_parts=" << vec_parts << "\n";
            continue;
        }

        auto centroid_to_vec_part = build_centroid_to_vec_part_equal_split(centroids.rows, vec_parts);
        vector<int> q_vec_part = assign_query_vec_part(queries, centroids, centroid_to_vec_part);
        auto base_parts = build_base_vec_partitions(base.rows, cluster_ids, centroid_to_vec_part, vec_parts);
        auto representative_ids = compute_representative_vectors_by_centroid(base, centroids, cluster_ids);
        string name = "D" + to_string(dim_parts) + "_V" + to_string(vec_parts);

        auto alpha_cfg = (cfg.alpha < 0.0)
            ? alpha_from_partition_shape(dim_parts, vec_parts)
            : make_pair(cfg.alpha, string("fixed"));

        PlanMetrics m = run_plan(
            name,
            base,
            centroids,
            cluster_ids,
            queries,
            gt,
            q_vec_part,
            base_parts,
            dim_parts,
            vec_parts,
            cfg.topk,
            alpha_cfg.first,
            alpha_cfg.second,
            cfg.comm_weight,
            cfg.prewarm_size,
            cfg.nprobe,
            cfg.enable_pruning,
            cfg.seed
        );

        // Optional alpha grid search per plan: choose alpha at the beginning.
        if (!cfg.alpha_candidates.empty()) {
            const double base_cost = m.total_comp + m.total_comm;
            double best_alpha = cfg.alpha_candidates[0];
            double best_cost = base_cost + best_alpha * m.imbalance;
            for (double a : cfg.alpha_candidates) {
                double cst = base_cost + a * m.imbalance;
                alpha_sweep_rows.push_back({name, a, cst, m.total_comp, m.total_comm, m.imbalance});
                if (cst < best_cost) {
                    best_cost = cst;
                    best_alpha = a;
                }
            }
            m.alpha_used = best_alpha;
            m.alpha_profile = "grid_search";
            m.total_cost = best_cost;
        }

        rows.push_back(m);
        if (!has_best || m.total_cost < best.total_cost) {
            best = m;
            has_best = true;
        }

        write_machine_layout_csv(
            fs::path(cfg.output_dir) / ("machine_layout_" + name + ".csv"),
            dim_parts,
            vec_parts,
            base.cols
        );
        write_master_mapping_json(
            fs::path(cfg.output_dir) / ("master_mapping_" + name + ".json"),
            dim_parts,
            vec_parts,
            base.cols,
            representative_ids
        );
        write_query_centroid_distance_map_csv(
            fs::path(cfg.output_dir) / ("query_centroid_distance_map_" + name + ".csv"),
            q2c_dists,
            centroid_to_vec_part
        );
        write_node_load_json(fs::path(cfg.output_dir) / ("node_load_" + name + ".json"), m);
        write_node_load_csv(fs::path(cfg.output_dir) / ("node_load_" + name + ".csv"), m);
        write_node_throughput_csv(fs::path(cfg.output_dir) / ("node_throughput_" + name + ".csv"), m);
        write_per_query_metrics_csv(fs::path(cfg.output_dir) / ("per_query_metrics_" + name + ".csv"), m);
        cout << fixed << setprecision(4)
             << "plan " << name
             << " (alpha=" << scientific << setprecision(3) << m.alpha_used
             << ", profile=" << m.alpha_profile << fixed << setprecision(4) << ")"
             << ": total_cost=" << m.total_cost
             << ", comp=" << m.total_comp
             << ", comm=" << m.total_comm
             << ", imbalance=" << m.imbalance
             << ", qps=" << setprecision(2) << m.qps
             << ", recall@10=" << setprecision(4) << m.recall_at_10
             << "\n";
    }

    require(!rows.empty(), "no plan was evaluated");

    write_plan_results_csv(fs::path(cfg.output_dir) / "plan_results.csv", rows);
    write_best_plan_json(fs::path(cfg.output_dir) / "best_plan.json", best);
    if (!alpha_sweep_rows.empty()) {
        ofstream out(fs::path(cfg.output_dir) / "alpha_sweep_results.csv");
        require(out.good(), "cannot write alpha sweep csv");
        out << "plan,alpha,total_cost,total_comp,total_comm,imbalance\n";
        for (const auto& r : alpha_sweep_rows) {
            out << get<0>(r) << ","
                << scientific << setprecision(6) << get<1>(r) << ","
                << fixed << setprecision(6) << get<2>(r) << ","
                << get<3>(r) << ","
                << get<4>(r) << ","
                << get<5>(r) << "\n";
        }
    }

    cout << fixed << setprecision(4)
         << "evaluate done: best plan=" << best.plan
         << " total_cost=" << best.total_cost << "\n";
}

static void stage_final(const Config& cfg) {
    fs::create_directories(cfg.output_dir);

    MatrixF base = read_fvecs(fs::path(cfg.dataset_dir) / "cifar60k_base.fvecs");
    MatrixF centroids = read_fvecs(fs::path(cfg.dataset_dir) / "cifar60k_centroid_128.fvecs");
    MatrixI cluster_ids = read_ivecs(fs::path(cfg.dataset_dir) / "cifar60k_cluster_id_128.ivecs");

    auto queries = load_queries_bin(fs::path(cfg.output_dir) / "queries.bin");
    auto gt = load_gt_bin(fs::path(cfg.output_dir) / "gt_topk.bin");
    BestPlan b = read_best_plan_json(fs::path(cfg.output_dir) / "best_plan.json");

    require(centroids.rows % b.vec_parts == 0,
            "best plan vec_parts does not evenly divide centroid count");
    auto centroid_to_vec_part = build_centroid_to_vec_part_equal_split(centroids.rows, b.vec_parts);
    vector<int> q_vec_part = assign_query_vec_part(queries, centroids, centroid_to_vec_part);
    auto base_parts = build_base_vec_partitions(base.rows, cluster_ids, centroid_to_vec_part, b.vec_parts);

    PlanMetrics m = run_plan(
        b.plan,
        base,
        centroids,
        cluster_ids,
        queries,
        gt,
        q_vec_part,
        base_parts,
        b.dim_parts,
        b.vec_parts,
        cfg.topk,
        (cfg.alpha < 0.0 ? b.alpha_used : cfg.alpha),
        (cfg.alpha < 0.0 ? b.alpha_profile : "fixed"),
        cfg.comm_weight,
            cfg.prewarm_size,
            cfg.nprobe,
            cfg.enable_pruning,
            cfg.seed
        );

    write_final_metrics_json(fs::path(cfg.output_dir) / "final_metrics.json", m);
    write_node_throughput_csv(fs::path(cfg.output_dir) / "node_throughput_final.csv", m);
    write_per_query_metrics_csv(fs::path(cfg.output_dir) / "per_query_metrics_final.csv", m);
    write_node_throughput_csv(fs::path(cfg.output_dir) / ("node_throughput_" + m.plan + ".csv"), m);
    write_per_query_metrics_csv(fs::path(cfg.output_dir) / ("per_query_metrics_" + m.plan + ".csv"), m);

    cout << fixed << setprecision(2)
         << "final done: plan=" << m.plan
         << " qps=" << m.qps
         << " recall@10=" << setprecision(4) << m.recall_at_10
         << " comp=" << setprecision(4) << m.total_comp
         << " comm=" << m.total_comm
         << " imbalance=" << m.imbalance
         << " overall_node_throughput=" << m.overall_node_throughput
         << "\n";
}

int main(int argc, char** argv) {
    try {
        Config cfg = parse_args(argc, argv);
        if (cfg.stage == "prepare" || cfg.stage == "all") stage_prepare(cfg);
        if (cfg.stage == "evaluate" || cfg.stage == "all") stage_evaluate(cfg);
        if (cfg.stage == "final" || cfg.stage == "all") stage_final(cfg);
        return 0;
    } catch (const exception& e) {
        cerr << "error: " << e.what() << "\n";
        cerr << "usage: ./harmony_pipeline_cpp <prepare|evaluate|final|all> [options]\n";
        return 1;
    }
}
