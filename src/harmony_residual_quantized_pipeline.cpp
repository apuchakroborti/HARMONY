#include <algorithm>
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

struct QuantizedResidualBase {
    int rows = 0;
    int cols = 0;
    double error_bound = 0.05;
    vector<int8_t> value_i8;
    vector<int16_t> centroid_id;
    uint64_t original_fp_bytes = 0;
    uint64_t centroid_vector_bytes = 0;
    uint64_t quantized_value_bytes = 0;
    uint64_t centroid_id_bytes = 0;
    uint64_t original_total_bytes = 0;
    uint64_t quantized_total_bytes = 0;
    int original_bits_per_dim = 32;
    int quantized_bits_per_dim = 8;

    int8_t value_at(int row, int col) const {
        return value_i8[static_cast<size_t>(row) * cols + col];
    }
};

struct QuantizedStoragePaths {
    fs::path storage_dir;
    fs::path quantized_file;
    fs::path centroid_file;
    fs::path cluster_label_file;
    fs::path manifest_file;
};

template <typename T>
class SafeQueue {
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

private:
    queue<T> q_;
    mutex m_;
    condition_variable cv_;
};

struct Config {
    string stage = "all";
    string dataset_dir = "/home/achakroborti1/ann-benchmark/forked_RaBitQ/RaBitQ/data/cifar60k";
    string output_dir = "outputs/harmony_quantized_cpp";
    int topk = 10;
    int nq = 100;
    int seed = 42;
    int num_workers = 8;
    double alpha = 1e-6;
    double comm_weight = 1.0;
    int prewarm_size = 128;
    int nprobe = 4;
    bool enable_pruning = false;
    double error_bound = 0.05;
    double db_keep_ratio = 0.9999;
    vector<pair<int, int>> plans = {{8, 1}, {4, 2}, {2, 4}, {1, 8}};
};

struct BestPlan {
    string plan;
    int dim_parts = 0;
    int vec_parts = 0;
    double alpha_used = 0.0;
    string alpha_profile = "fixed";
};

struct QueryMessage {
    int query_id = -1;
    bool stop = false;
    vector<int> candidate_ids;
    vector<int16_t> candidate_centroids;
    vector<int16_t> candidate_slots;
    vector<float> partial_dists;
    vector<int16_t> query_bins;
    int query_dim = 0;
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
    double recall_at_k = 0.0;
    double wall_time_sec = 0.0;
    double alpha_used = 0.0;
    string alpha_profile = "fixed";
    uint64_t original_fp_bytes = 0;
    uint64_t centroid_vector_bytes = 0;
    uint64_t quantized_value_bytes = 0;
    uint64_t centroid_id_bytes = 0;
    uint64_t original_total_bytes = 0;
    uint64_t quantized_total_bytes = 0;
    int original_bits_per_dim = 32;
    int quantized_bits_per_dim = 8;
    double quantized_storage_ratio = 0.0;
    vector<double> node_comp_load;
};

static void require(bool cond, const string& msg) {
    if (!cond) throw runtime_error(msg);
}

static MatrixF read_fvecs(const fs::path& p) {
    ifstream in(p, ios::binary);
    require(in.good(), "cannot open fvecs: " + p.string());
    int32_t dim = 0;
    in.read(reinterpret_cast<char*>(&dim), sizeof(int32_t));
    require(in.good() && dim > 0, "invalid fvecs header: " + p.string());

    in.seekg(0, ios::end);
    streamoff bytes = in.tellg();
    int64_t stride = static_cast<int64_t>(dim + 1) * sizeof(int32_t);
    require(bytes % stride == 0, "corrupt fvecs size: " + p.string());
    int rows = static_cast<int>(bytes / stride);
    in.seekg(0, ios::beg);

    MatrixF m;
    m.rows = rows;
    m.cols = dim;
    m.data.resize(static_cast<size_t>(rows) * dim);

    vector<int32_t> row(static_cast<size_t>(dim) + 1);
    for (int r = 0; r < rows; ++r) {
        in.read(reinterpret_cast<char*>(row.data()), stride);
        require(in.good() && row[0] == dim, "corrupt fvecs row: " + p.string());
        const float* src = reinterpret_cast<const float*>(row.data() + 1);
        float* dst = m.row_ptr(r);
        for (int c = 0; c < dim; ++c) dst[c] = src[c];
    }
    return m;
}

static MatrixI read_ivecs(const fs::path& p) {
    ifstream in(p, ios::binary);
    require(in.good(), "cannot open ivecs: " + p.string());
    int32_t dim = 0;
    in.read(reinterpret_cast<char*>(&dim), sizeof(int32_t));
    require(in.good() && dim > 0, "invalid ivecs header: " + p.string());

    in.seekg(0, ios::end);
    streamoff bytes = in.tellg();
    int64_t stride = static_cast<int64_t>(dim + 1) * sizeof(int32_t);
    require(bytes % stride == 0, "corrupt ivecs size: " + p.string());
    int rows = static_cast<int>(bytes / stride);
    in.seekg(0, ios::beg);

    MatrixI m;
    m.rows = rows;
    m.cols = dim;
    m.data.resize(static_cast<size_t>(rows) * dim);

    vector<int32_t> row(static_cast<size_t>(dim) + 1);
    for (int r = 0; r < rows; ++r) {
        in.read(reinterpret_cast<char*>(row.data()), stride);
        require(in.good() && row[0] == dim, "corrupt ivecs row: " + p.string());
        int32_t* dst = m.row_ptr(r);
        for (int c = 0; c < dim; ++c) dst[c] = row[c + 1];
    }
    return m;
}

static float l2_sq(const float* a, const float* b, int dim) {
    float s = 0.0f;
    for (int i = 0; i < dim; ++i) {
        float d = a[i] - b[i];
        s += d * d;
    }
    return s;
}

static vector<pair<int, int>> split_ranges(int total, int parts) {
    vector<pair<int, int>> out;
    int base = total / parts;
    int rem = total % parts;
    int start = 0;
    for (int i = 0; i < parts; ++i) {
        int width = base + (i < rem ? 1 : 0);
        out.push_back({start, start + width});
        start += width;
    }
    return out;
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
    vector<pair<float, int>> dist;
    dist.reserve(base.rows);
    for (int i = 0; i < base.rows; ++i) {
        dist.push_back({l2_sq(base.row_ptr(i), q.data(), base.cols), i});
    }
    int k = min(topk, static_cast<int>(dist.size()));
    if (k == 0) return {};
    nth_element(dist.begin(), dist.begin() + (k - 1), dist.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
    dist.resize(k);
    sort(dist.begin(), dist.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    vector<int> out;
    out.reserve(k);
    for (const auto& kv : dist) out.push_back(kv.second);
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
    for (int id : ids) out << id << "\n";
}

static int8_t quantize_signed_bin(float residual, double error_bound) {
    double scaled = static_cast<double>(residual) / (2.0 * error_bound);
    int q = static_cast<int>(llround(scaled));
    q = max(-127, min(127, q));
    return static_cast<int8_t>(q);
}

static int16_t quantize_query_bin_no_clip(float residual, double error_bound) {
    double scaled = static_cast<double>(residual) / (2.0 * error_bound);
    int q = static_cast<int>(llround(scaled));
    q = max(static_cast<int>(numeric_limits<int16_t>::min()), min(static_cast<int>(numeric_limits<int16_t>::max()), q));
    return static_cast<int16_t>(q);
}

static float quantized_distance_scale(double error_bound) {
    double step = 2.0 * error_bound;
    return static_cast<float>(step * step);
}

static fs::path resolve_shared_storage_dir(const fs::path& output_dir, const string& method_name) {
    if (output_dir.parent_path().filename() == "runs") {
        return output_dir.parent_path().parent_path().parent_path() / "storage" / method_name;
    }
    return output_dir / "storage" / method_name;
}

static void copy_file_once(const fs::path& src, const fs::path& dst) {
    if (!fs::exists(dst)) {
        fs::create_directories(dst.parent_path());
        fs::copy_file(src, dst, fs::copy_options::overwrite_existing);
    }
}

static void write_i8_matrix_bin(const fs::path& p, int rows, int cols, const vector<int8_t>& data) {
    ofstream out(p, ios::binary);
    require(out.good(), "cannot write quantized residuals: " + p.string());
    int32_t r = rows;
    int32_t c = cols;
    out.write(reinterpret_cast<const char*>(&r), sizeof(int32_t));
    out.write(reinterpret_cast<const char*>(&c), sizeof(int32_t));
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<streamsize>(data.size() * sizeof(int8_t)));
}

static QuantizedResidualBase quantize_base_residuals(const MatrixF& base,
                                                     const MatrixF& centroids,
                                                     const MatrixI& cluster_ids,
                                                     double error_bound) {
    require(error_bound > 0.0, "error_bound must be > 0");
    QuantizedResidualBase qb;
    qb.rows = base.rows;
    qb.cols = base.cols;
    qb.error_bound = error_bound;
    qb.value_i8.resize(static_cast<size_t>(base.rows) * base.cols, 0);
    qb.centroid_id.resize(base.rows, 0);

    int known = min(base.rows, cluster_ids.rows);
    for (int i = 0; i < base.rows; ++i) {
        int cid = (i < known)
            ? cluster_ids.data[static_cast<size_t>(i) * cluster_ids.cols]
            : (i % centroids.rows);
        if (cid < 0 || cid >= centroids.rows) cid = i % centroids.rows;
        qb.centroid_id[i] = static_cast<int16_t>(cid);

        const float* x = base.row_ptr(i);
        const float* c = centroids.row_ptr(cid);
        for (int d = 0; d < base.cols; ++d) {
            qb.value_i8[static_cast<size_t>(i) * base.cols + d] = quantize_signed_bin(x[d] - c[d], error_bound);
        }
    }
    return qb;
}

static vector<int> build_centroid_to_vec_part_equal_split(int centroid_count, int vec_parts) {
    auto ranges = split_ranges(centroid_count, vec_parts);
    vector<int> out(centroid_count, 0);
    for (int v = 0; v < vec_parts; ++v) {
        for (int c = ranges[v].first; c < ranges[v].second; ++c) out[c] = v;
    }
    return out;
}

static vector<vector<int>> build_base_centroid_partitions(const QuantizedResidualBase& qb,
                                                          int centroid_count) {
    vector<vector<int>> parts(centroid_count);
    for (int i = 0; i < qb.rows; ++i) {
        int cid = qb.centroid_id[i];
        if (cid < 0 || cid >= centroid_count) cid = i % centroid_count;
        parts[cid].push_back(i);
    }
    return parts;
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

static vector<int> compute_representative_vectors_by_centroid(const QuantizedResidualBase& qb,
                                                              int centroid_count) {
    vector<int> reps(centroid_count, 0);
    vector<float> best_norm(centroid_count, numeric_limits<float>::infinity());
    for (int bid = 0; bid < qb.rows; ++bid) {
        int cid = qb.centroid_id[bid];
        if (cid < 0 || cid >= centroid_count) continue;
        float norm = 0.0f;
        for (int d = 0; d < qb.cols; ++d) {
            float v = static_cast<float>(qb.value_at(bid, d));
            norm += v * v;
        }
        if (norm < best_norm[cid]) {
            best_norm[cid] = norm;
            reps[cid] = bid;
        }
    }
    return reps;
}

static void quantize_query_residual(const vector<float>& query,
                                    const float* centroid,
                                    double error_bound,
                                    vector<int16_t>& out_bins) {
    int dim = static_cast<int>(query.size());
    out_bins.resize(dim);
    for (int d = 0; d < dim; ++d) {
        out_bins[d] = quantize_query_bin_no_clip(query[d] - centroid[d], error_bound);
    }
}

static float quantized_distance_for_vector(const QuantizedResidualBase& qb,
                                           int bid,
                                           const vector<int16_t>& qbins) {
    float dist = 0.0f;
    float scale = quantized_distance_scale(qb.error_bound);
    for (int d = 0; d < qb.cols; ++d) {
        float diff = static_cast<float>(qb.value_at(bid, d)) - static_cast<float>(qbins[d]);
        dist += scale * diff * diff;
    }
    return dist;
}

static vector<float> prewarm_thresholds_per_query(const vector<vector<float>>& queries,
                                                  const MatrixF& centroids,
                                                  const QuantizedResidualBase& qb,
                                                  const vector<int>& representative_ids,
                                                  double error_bound,
                                                  int topk) {
    vector<float> thresholds(queries.size(), numeric_limits<float>::infinity());
    for (size_t qid = 0; qid < queries.size(); ++qid) {
        priority_queue<float> heap;
        auto heap_insert = [&](float d) {
            if (static_cast<int>(heap.size()) < topk) {
                heap.push(d);
            } else if (d < heap.top()) {
                heap.pop();
                heap.push(d);
            }
        };

        vector<int16_t> qbins;
        for (int bid : representative_ids) {
            int cid = qb.centroid_id[bid];
            quantize_query_residual(
                queries[qid],
                centroids.row_ptr(cid),
                error_bound,
                qbins
            );
            heap_insert(quantized_distance_for_vector(qb, bid, qbins));
        }
        if (!heap.empty()) thresholds[qid] = heap.top();
    }
    return thresholds;
}

class Worker {
public:
    Worker(int node_id,
           int dim_start,
           int dim_end,
           int topk,
           const QuantizedResidualBase* qb,
           SafeQueue<QueryMessage>* in_q,
           vector<SafeQueue<QueryMessage>>* all_q,
           SafeQueue<QueryResult>* out_q,
           vector<double>* node_load,
           mutex* node_load_mtx)
        : node_id_(node_id),
          dim_start_(dim_start),
          dim_end_(dim_end),
          topk_(topk),
          qb_(qb),
          in_q_(in_q),
          all_q_(all_q),
          out_q_(out_q),
          node_load_(node_load),
          node_load_mtx_(node_load_mtx) {}

    void start() { th_ = thread(&Worker::run, this); }
    void join() { if (th_.joinable()) th_.join(); }

private:
    int node_id_;
    int dim_start_;
    int dim_end_;
    int topk_;
    const QuantizedResidualBase* qb_;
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
                msg.comm_bytes += static_cast<double>(msg.candidate_ids.size()) * 20.0;
                (*all_q_)[nxt].push(std::move(msg));
            }
        }
    }

    void process(QueryMessage& msg) {
        if (msg.candidate_ids.empty()) return;
        int local_dim = dim_end_ - dim_start_;
        float scale = quantized_distance_scale(qb_->error_bound);
        for (size_t i = 0; i < msg.candidate_ids.size(); ++i) {
            int bid = msg.candidate_ids[i];
            int slot = msg.candidate_slots[i];
            size_t qoff = static_cast<size_t>(slot) * msg.query_dim;
            float dist_add = 0.0f;
            for (int d = dim_start_; d < dim_end_; ++d) {
                float diff = static_cast<float>(qb_->value_at(bid, d)) - static_cast<float>(msg.query_bins[qoff + d]);
                dist_add += scale * diff * diff;
            }
            msg.partial_dists[i] += dist_add;
        }

        double comp_here = static_cast<double>(msg.candidate_ids.size()) * local_dim;
        msg.comp_cost += comp_here;
        {
            lock_guard<mutex> lk(*node_load_mtx_);
            (*node_load_)[node_id_] += comp_here;
        }

        if (msg.enable_pruning && isfinite(msg.threshold)) {
            vector<int> keep_ids;
            vector<int16_t> keep_centroids;
            vector<int16_t> keep_slots;
            vector<float> keep_dist;
            for (size_t i = 0; i < msg.candidate_ids.size(); ++i) {
                if (msg.partial_dists[i] <= msg.threshold) {
                    keep_ids.push_back(msg.candidate_ids[i]);
                    keep_centroids.push_back(msg.candidate_centroids[i]);
                    keep_slots.push_back(msg.candidate_slots[i]);
                    keep_dist.push_back(msg.partial_dists[i]);
                }
            }
            msg.candidate_ids.swap(keep_ids);
            msg.candidate_centroids.swap(keep_centroids);
            msg.candidate_slots.swap(keep_slots);
            msg.partial_dists.swap(keep_dist);
        }
    }

    vector<pair<int, float>> finalize(const QueryMessage& msg) {
        vector<pair<float, int>> pairs;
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
        for (const auto& kv : pairs) out.push_back({kv.second, kv.first});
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
            if (g.find(kv.first) != g.end()) local++;
        }
        hit += local;
        total += k;
    }
    return total > 0.0 ? hit / total : 0.0;
}

static QuantizedStoragePaths make_quantized_storage_paths(const fs::path& output_dir) {
    QuantizedStoragePaths paths;
    paths.storage_dir = resolve_shared_storage_dir(output_dir, "quantized_residual");
    paths.quantized_file = paths.storage_dir / "quantized_residuals_int8.bin";
    paths.centroid_file = paths.storage_dir / "centroids.fvecs";
    paths.cluster_label_file = paths.storage_dir / "cluster_labels.ivecs";
    paths.manifest_file = paths.storage_dir / "storage_manifest.json";
    return paths;
}

static QuantizedResidualBase load_quantized_base(const fs::path& quantized_file,
                                                 const fs::path& centroid_file,
                                                 const fs::path& cluster_label_file,
                                                 const fs::path& base_file,
                                                 double error_bound) {
    MatrixF centroids = read_fvecs(centroid_file);
    MatrixI cluster_ids = read_ivecs(cluster_label_file);

    ifstream in(quantized_file, ios::binary);
    require(in.good(), "cannot read quantized residuals: " + quantized_file.string());
    int32_t rows = 0;
    int32_t cols = 0;
    in.read(reinterpret_cast<char*>(&rows), sizeof(int32_t));
    in.read(reinterpret_cast<char*>(&cols), sizeof(int32_t));
    require(rows > 0 && cols > 0, "invalid quantized residual header: " + quantized_file.string());

    QuantizedResidualBase qb;
    qb.rows = rows;
    qb.cols = cols;
    qb.error_bound = error_bound;
    qb.value_i8.resize(static_cast<size_t>(rows) * cols);
    in.read(reinterpret_cast<char*>(qb.value_i8.data()), static_cast<streamsize>(qb.value_i8.size() * sizeof(int8_t)));
    require(in.good(), "corrupt quantized residual file: " + quantized_file.string());

    qb.centroid_id.resize(rows, 0);
    int known = min(rows, cluster_ids.rows);
    for (int i = 0; i < rows; ++i) {
        int cid = (i < known) ? cluster_ids.data[static_cast<size_t>(i) * cluster_ids.cols] : (i % centroids.rows);
        if (cid < 0 || cid >= centroids.rows) cid = i % centroids.rows;
        qb.centroid_id[i] = static_cast<int16_t>(cid);
    }

    qb.original_fp_bytes = fs::file_size(base_file);
    qb.centroid_vector_bytes = fs::file_size(centroid_file);
    qb.quantized_value_bytes = fs::file_size(quantized_file);
    qb.centroid_id_bytes = fs::file_size(cluster_label_file);
    qb.original_total_bytes = qb.original_fp_bytes + qb.centroid_vector_bytes + qb.centroid_id_bytes;
    qb.quantized_total_bytes = qb.quantized_value_bytes + qb.centroid_vector_bytes + qb.centroid_id_bytes;
    return qb;
}

static void write_quantized_storage_manifest(const fs::path& p,
                                             const fs::path& base_file,
                                             const fs::path& centroid_file,
                                             const fs::path& cluster_label_file,
                                             const fs::path& quantized_file,
                                             const QuantizedResidualBase& qb) {
    ofstream out(p);
    require(out.good(), "cannot write quantized storage manifest: " + p.string());
    out << "{\n";
    out << "  \"base_file\": \"" << base_file.string() << "\",\n";
    out << "  \"centroid_file\": \"" << centroid_file.string() << "\",\n";
    out << "  \"cluster_label_file\": \"" << cluster_label_file.string() << "\",\n";
    out << "  \"quantized_file\": \"" << quantized_file.string() << "\",\n";
    out << "  \"original_fp_bytes\": " << qb.original_fp_bytes << ",\n";
    out << "  \"centroid_vector_bytes\": " << qb.centroid_vector_bytes << ",\n";
    out << "  \"centroid_id_bytes\": " << qb.centroid_id_bytes << ",\n";
    out << "  \"quantized_value_bytes\": " << qb.quantized_value_bytes << ",\n";
    out << "  \"original_total_bytes\": " << qb.original_total_bytes << ",\n";
    out << "  \"quantized_total_bytes\": " << qb.quantized_total_bytes << "\n";
    out << "}\n";
}

static QuantizedResidualBase ensure_quantized_storage(const Config& cfg, const QuantizedStoragePaths& paths) {
    fs::create_directories(paths.storage_dir);
    fs::path base_file = fs::path(cfg.dataset_dir) / "cifar60k_base.fvecs";
    fs::path centroid_src = fs::path(cfg.dataset_dir) / "cifar60k_centroid_128.fvecs";
    fs::path cluster_src = fs::path(cfg.dataset_dir) / "cifar60k_cluster_id_128.ivecs";

    if (fs::exists(paths.quantized_file) && fs::exists(paths.centroid_file) && fs::exists(paths.cluster_label_file)) {
        return load_quantized_base(paths.quantized_file, paths.centroid_file, paths.cluster_label_file, base_file, cfg.error_bound);
    }

    MatrixF base = read_fvecs(base_file);
    MatrixF centroids = read_fvecs(centroid_src);
    MatrixI cluster_ids = read_ivecs(cluster_src);
    QuantizedResidualBase qb = quantize_base_residuals(base, centroids, cluster_ids, cfg.error_bound);

    copy_file_once(centroid_src, paths.centroid_file);
    copy_file_once(cluster_src, paths.cluster_label_file);
    write_i8_matrix_bin(paths.quantized_file, qb.rows, qb.cols, qb.value_i8);

    qb.original_fp_bytes = fs::file_size(base_file);
    qb.centroid_vector_bytes = fs::file_size(paths.centroid_file);
    qb.quantized_value_bytes = fs::file_size(paths.quantized_file);
    qb.centroid_id_bytes = fs::file_size(paths.cluster_label_file);
    qb.original_total_bytes = qb.original_fp_bytes + qb.centroid_vector_bytes + qb.centroid_id_bytes;
    qb.quantized_total_bytes = qb.quantized_value_bytes + qb.centroid_vector_bytes + qb.centroid_id_bytes;
    write_quantized_storage_manifest(paths.manifest_file, base_file, paths.centroid_file, paths.cluster_label_file, paths.quantized_file, qb);
    return qb;
}

static PlanMetrics run_plan(const string& plan_name,
                            const QuantizedResidualBase& qb,
                            const MatrixF& centroids,
                            const vector<int>& representative_ids,
                            const vector<vector<int>>& base_centroid_parts,
                            const vector<vector<float>>& queries,
                            const vector<vector<int>>& gt_topk,
                            int dim_parts,
                            int vec_parts,
                            int topk,
                            double alpha,
                            const string& alpha_profile,
                            double comm_weight,
                            int prewarm_size,
                            int nprobe,
                            bool enable_pruning,
                            double error_bound,
                            int seed) {
    (void)prewarm_size;
    (void)seed;
    int n_workers = dim_parts * vec_parts;
    auto dim_ranges = split_ranges(qb.cols, dim_parts);
    auto centroid_to_vec_part = build_centroid_to_vec_part_equal_split(centroids.rows, vec_parts);
    auto thresholds = prewarm_thresholds_per_query(queries, centroids, qb, representative_ids, error_bound, topk);
    auto q2c_dists = compute_query_centroid_distances(queries, centroids);

    vector<SafeQueue<QueryMessage>> worker_queues(n_workers);
    SafeQueue<QueryResult> result_queue;
    vector<double> node_comp_load(n_workers, 0.0);
    mutex node_load_mtx;
    vector<unique_ptr<Worker>> workers;
    workers.reserve(n_workers);
    for (int v = 0; v < vec_parts; ++v) {
        for (int d = 0; d < dim_parts; ++d) {
            int node_id = v * dim_parts + d;
            workers.push_back(make_unique<Worker>(
                node_id,
                dim_ranges[d].first,
                dim_ranges[d].second,
                topk,
                &qb,
                &worker_queues[node_id],
                &worker_queues,
                &result_queue,
                &node_comp_load,
                &node_load_mtx
            ));
        }
    }
    for (auto& w : workers) w->start();

    auto wall_start = chrono::steady_clock::now();
    size_t total_msgs = 0;
    for (size_t qid = 0; qid < queries.size(); ++qid) {
        int probe_centroids = min(max(1, nprobe), centroids.rows);
        vector<int> cids(centroids.rows);
        iota(cids.begin(), cids.end(), 0);
        partial_sort(
            cids.begin(),
            cids.begin() + probe_centroids,
            cids.end(),
            [&](int a, int b) { return q2c_dists[qid][a] < q2c_dists[qid][b]; }
        );

        vector<int16_t> query_bins_flat(static_cast<size_t>(probe_centroids) * qb.cols, 0);
        for (int slot = 0; slot < probe_centroids; ++slot) {
            vector<int16_t> qbins;
            int cid = cids[slot];
            quantize_query_residual(
                queries[qid],
                centroids.row_ptr(cid),
                error_bound,
                qbins
            );
            copy(qbins.begin(), qbins.end(), query_bins_flat.begin() + static_cast<size_t>(slot) * qb.cols);
        }

        vector<vector<int>> cand_ids_by_vp(vec_parts);
        vector<vector<int16_t>> cand_centroids_by_vp(vec_parts);
        vector<vector<int16_t>> cand_slots_by_vp(vec_parts);
        for (int slot = 0; slot < probe_centroids; ++slot) {
            int cid = cids[slot];
            int vp = centroid_to_vec_part[cid];
            for (int bid : base_centroid_parts[cid]) {
                cand_ids_by_vp[vp].push_back(bid);
                cand_centroids_by_vp[vp].push_back(static_cast<int16_t>(cid));
                cand_slots_by_vp[vp].push_back(static_cast<int16_t>(slot));
            }
        }

        for (int vp = 0; vp < vec_parts; ++vp) {
            if (cand_ids_by_vp[vp].empty()) continue;
            QueryMessage msg;
            msg.query_id = static_cast<int>(qid);
            msg.candidate_ids = std::move(cand_ids_by_vp[vp]);
            msg.candidate_centroids = std::move(cand_centroids_by_vp[vp]);
            msg.candidate_slots = std::move(cand_slots_by_vp[vp]);
            msg.partial_dists.assign(msg.candidate_ids.size(), 0.0f);
            msg.query_bins = query_bins_flat;
            msg.query_dim = qb.cols;
            msg.threshold = enable_pruning ? thresholds[qid] : numeric_limits<float>::infinity();
            msg.enable_pruning = enable_pruning;
            msg.route.reserve(dim_parts);
            for (int d = 0; d < dim_parts; ++d) msg.route.push_back(vp * dim_parts + d);
            total_msgs += 1;
            worker_queues[msg.route[0]].push(std::move(msg));
        }
    }

    vector<QueryResult> raw_results;
    raw_results.reserve(total_msgs);
    for (size_t i = 0; i < total_msgs; ++i) raw_results.push_back(result_queue.pop());

    vector<QueryResult> merged(queries.size());
    for (size_t qid = 0; qid < queries.size(); ++qid) merged[qid].query_id = static_cast<int>(qid);
    for (const auto& r : raw_results) {
        auto& dst = merged[r.query_id];
        dst.comp_cost += r.comp_cost;
        dst.comm_bytes += r.comm_bytes;
        dst.topk_pairs.insert(dst.topk_pairs.end(), r.topk_pairs.begin(), r.topk_pairs.end());
    }
    for (auto& r : merged) {
        sort(r.topk_pairs.begin(), r.topk_pairs.end(),
             [](const auto& a, const auto& b) { return a.second < b.second; });
        vector<pair<int, float>> dedup;
        unordered_set<int> seen;
        for (const auto& kv : r.topk_pairs) {
            if (seen.insert(kv.first).second) dedup.push_back(kv);
            if (static_cast<int>(dedup.size()) >= topk) break;
        }
        r.topk_pairs.swap(dedup);
    }

    auto wall_end = chrono::steady_clock::now();
    double sec = chrono::duration<double>(wall_end - wall_start).count();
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
    double mean_load = accumulate(node_comp_load.begin(), node_comp_load.end(), 0.0) / max(1, n_workers);
    double imbalance = 0.0;
    for (double l : node_comp_load) {
        double diff = l - mean_load;
        imbalance += diff * diff;
    }
    imbalance /= max(1, n_workers);

    PlanMetrics m;
    m.plan = plan_name;
    m.dim_parts = dim_parts;
    m.vec_parts = vec_parts;
    m.total_comp = total_comp;
    m.total_comm = total_comm_bytes * comm_weight;
    m.imbalance = imbalance;
    m.total_cost = m.total_comp + m.total_comm + alpha * imbalance;
    m.qps = queries.empty() ? 0.0 : queries.size() / max(1e-9, sec);
    m.wall_time_sec = sec;
    m.alpha_used = alpha;
    m.alpha_profile = alpha_profile;
    m.recall_at_k = compute_recall_at_k(merged, gt_topk, topk);
    m.original_fp_bytes = qb.original_fp_bytes;
    m.centroid_vector_bytes = qb.centroid_vector_bytes;
    m.quantized_value_bytes = qb.quantized_value_bytes;
    m.centroid_id_bytes = qb.centroid_id_bytes;
    m.original_total_bytes = qb.original_total_bytes;
    m.quantized_total_bytes = qb.quantized_total_bytes;
    m.original_bits_per_dim = qb.original_bits_per_dim;
    m.quantized_bits_per_dim = qb.quantized_bits_per_dim;
    m.quantized_storage_ratio = qb.original_total_bytes == 0 ? 0.0
        : static_cast<double>(qb.quantized_total_bytes) / static_cast<double>(qb.original_total_bytes);
    m.node_comp_load = std::move(node_comp_load);
    return m;
}

static void write_plan_results_csv(const fs::path& p, const vector<PlanMetrics>& rows) {
    ofstream out(p);
    require(out.good(), "cannot write plan results: " + p.string());
    out << "plan,dim_parts,vec_parts,alpha_used,alpha_profile,total_comp,total_comm,imbalance,total_cost,qps,recall_at_k\n";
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
            << r.recall_at_k << "\n";
    }
}

static void write_best_plan_json(const fs::path& p, const PlanMetrics& m) {
    ofstream out(p);
    require(out.good(), "cannot write best plan: " + p.string());
    out << "{\n";
    out << "  \"plan\": \"" << m.plan << "\",\n";
    out << "  \"dim_parts\": " << m.dim_parts << ",\n";
    out << "  \"vec_parts\": " << m.vec_parts << ",\n";
    out << "  \"alpha_used\": " << m.alpha_used << ",\n";
    out << "  \"alpha_profile\": \"" << m.alpha_profile << "\"\n";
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
    require(regex_search(txt, m, plan_re), "missing plan in best_plan.json");
    b.plan = m[1];
    require(regex_search(txt, m, d_re), "missing dim_parts in best_plan.json");
    b.dim_parts = stoi(m[1]);
    require(regex_search(txt, m, v_re), "missing vec_parts in best_plan.json");
    b.vec_parts = stoi(m[1]);
    if (regex_search(txt, m, a_re)) b.alpha_used = stod(m[1]);
    if (regex_search(txt, m, ap_re)) b.alpha_profile = m[1];
    return b;
}

static void write_final_metrics_json(const fs::path& p, const PlanMetrics& m,
                                     double error_bound, double db_keep_ratio) {
    ofstream out(p);
    require(out.good(), "cannot write final metrics: " + p.string());
    out << "{\n";
    out << "  \"plan\": \"" << m.plan << "\",\n";
    out << "  \"dim_parts\": " << m.dim_parts << ",\n";
    out << "  \"vec_parts\": " << m.vec_parts << ",\n";
    out << "  \"error_bound\": " << error_bound << ",\n";
    out << "  \"db_keep_ratio\": " << db_keep_ratio << ",\n";
    out << "  \"qps\": " << fixed << setprecision(6) << m.qps << ",\n";
    out << "  \"recall_at_k\": " << m.recall_at_k << ",\n";
    out << "  \"alpha_used\": " << m.alpha_used << ",\n";
    out << "  \"alpha_profile\": \"" << m.alpha_profile << "\",\n";
    out << "  \"total_cost\": " << m.total_cost << ",\n";
    out << "  \"total_comp\": " << m.total_comp << ",\n";
    out << "  \"total_comm\": " << m.total_comm << ",\n";
    out << "  \"imbalance\": " << m.imbalance << ",\n";
    out << "  \"original_fp_bytes\": " << m.original_fp_bytes << ",\n";
    out << "  \"centroid_vector_bytes\": " << m.centroid_vector_bytes << ",\n";
    out << "  \"quantized_value_bytes\": " << m.quantized_value_bytes << ",\n";
    out << "  \"centroid_id_bytes\": " << m.centroid_id_bytes << ",\n";
    out << "  \"original_total_bytes\": " << m.original_total_bytes << ",\n";
    out << "  \"quantized_total_bytes\": " << m.quantized_total_bytes << ",\n";
    out << "  \"original_bits_per_dim\": " << m.original_bits_per_dim << ",\n";
    out << "  \"quantized_bits_per_dim\": " << m.quantized_bits_per_dim << ",\n";
    out << "  \"quantized_storage_ratio\": " << m.quantized_storage_ratio << "\n";
    out << "}\n";
}

static vector<pair<int, int>> parse_plans(int argc, char** argv, int& i) {
    vector<pair<int, int>> plans;
    while (i + 1 < argc) {
        string nxt = argv[i + 1];
        if (nxt.rfind("--", 0) == 0) break;
        auto pos = nxt.find('x');
        require(pos != string::npos, "invalid plan token: " + nxt);
        plans.push_back({stoi(nxt.substr(0, pos)), stoi(nxt.substr(pos + 1))});
        ++i;
    }
    require(!plans.empty(), "no plan tokens found");
    return plans;
}

static Config parse_args(int argc, char** argv) {
    Config cfg;
    if (argc >= 2) {
        string s = argv[1];
        if (s == "prepare" || s == "evaluate" || s == "final" || s == "all") cfg.stage = s;
    }
    for (int i = 2; i < argc; ++i) {
        string a = argv[i];
        auto need = [&](const string& k) {
            require(i + 1 < argc, "missing value for " + k);
            return string(argv[++i]);
        };
        if (a == "--dataset-dir") cfg.dataset_dir = need(a);
        else if (a == "--output-dir") cfg.output_dir = need(a);
        else if (a == "--topk") cfg.topk = stoi(need(a));
        else if (a == "--nq") cfg.nq = stoi(need(a));
        else if (a == "--seed") cfg.seed = stoi(need(a));
        else if (a == "--num-workers") cfg.num_workers = stoi(need(a));
        else if (a == "--alpha") cfg.alpha = stod(need(a));
        else if (a == "--comm-weight") cfg.comm_weight = stod(need(a));
        else if (a == "--prewarm-size") cfg.prewarm_size = stoi(need(a));
        else if (a == "--nprobe") cfg.nprobe = stoi(need(a));
        else if (a == "--enable-pruning") cfg.enable_pruning = true;
        else if (a == "--error-bound") cfg.error_bound = stod(need(a));
        else if (a == "--db-keep-ratio") cfg.db_keep_ratio = stod(need(a));
        else if (a == "--bit-width") (void)need(a);
        else if (a == "--plans") cfg.plans = parse_plans(argc, argv, i);
        else throw runtime_error("unknown arg: " + a);
    }
    require(cfg.topk > 0 && cfg.nq > 0, "topk and nq must be > 0");
    require(cfg.error_bound > 0.0, "error_bound must be > 0");
    require(cfg.db_keep_ratio > 0.0 && cfg.db_keep_ratio <= 1.0, "db_keep_ratio must be in (0,1]");
    return cfg;
}

static void stage_prepare(const Config& cfg) {
    fs::create_directories(cfg.output_dir);
    MatrixF all_queries = read_fvecs(fs::path(cfg.dataset_dir) / "cifar60k_query.fvecs");
    QuantizedStoragePaths storage_paths = make_quantized_storage_paths(fs::path(cfg.output_dir));
    QuantizedResidualBase qb = ensure_quantized_storage(cfg, storage_paths);
    MatrixF base = read_fvecs(fs::path(cfg.dataset_dir) / "cifar60k_base.fvecs");

    require(cfg.nq <= all_queries.rows, "nq exceeds available query count");
    vector<int> picked = random_unique_indices(all_queries.rows, cfg.nq, cfg.seed);
    vector<vector<float>> queries;
    vector<vector<int>> gt;
    for (int id : picked) {
        const float* src = all_queries.row_ptr(id);
        queries.emplace_back(src, src + all_queries.cols);
        gt.push_back(topk_exact_for_query(base, queries.back(), cfg.topk));
    }

    save_query_ids_txt(fs::path(cfg.output_dir) / "query_ids.txt", picked);
    save_queries_bin(fs::path(cfg.output_dir) / "queries.bin", queries);
    save_gt_bin(fs::path(cfg.output_dir) / "gt_topk.bin", gt);

    ofstream meta(fs::path(cfg.output_dir) / "quantized_prepare_meta.json");
    require(meta.good(), "cannot write prepare meta");
    meta << "{\n";
    meta << "  \"dataset_dir\": \"" << cfg.dataset_dir << "\",\n";
    meta << "  \"nq\": " << cfg.nq << ",\n";
    meta << "  \"topk\": " << cfg.topk << ",\n";
    meta << "  \"error_bound\": " << cfg.error_bound << ",\n";
    meta << "  \"db_keep_ratio\": " << cfg.db_keep_ratio << ",\n";
    meta << "  \"quantized_bits_per_dim\": " << qb.quantized_bits_per_dim << "\n";
    meta << "}\n";

    cout << "prepare done: residual-quantized query set saved in " << cfg.output_dir << "\n";
}

static void stage_evaluate(const Config& cfg) {
    fs::create_directories(cfg.output_dir);
    auto queries = load_queries_bin(fs::path(cfg.output_dir) / "queries.bin");
    auto gt = load_gt_bin(fs::path(cfg.output_dir) / "gt_topk.bin");
    QuantizedStoragePaths storage_paths = make_quantized_storage_paths(fs::path(cfg.output_dir));
    QuantizedResidualBase qb = ensure_quantized_storage(cfg, storage_paths);
    MatrixF centroids = read_fvecs(storage_paths.centroid_file);
    auto reps = compute_representative_vectors_by_centroid(qb, centroids.rows);
    auto base_centroid_parts = build_base_centroid_partitions(qb, centroids.rows);

    vector<PlanMetrics> rows;
    bool has_best = false;
    PlanMetrics best;
    for (auto [dim_parts, vec_parts] : cfg.plans) {
        int workers = dim_parts * vec_parts;
        if (workers != cfg.num_workers) continue;
        if (centroids.rows % vec_parts != 0) continue;
        string name = "D" + to_string(dim_parts) + "_V" + to_string(vec_parts);
        PlanMetrics m = run_plan(
            name,
            qb,
            centroids,
            reps,
            base_centroid_parts,
            queries,
            gt,
            dim_parts,
            vec_parts,
            cfg.topk,
            cfg.alpha,
            "fixed",
            cfg.comm_weight,
            cfg.prewarm_size,
            cfg.nprobe,
            cfg.enable_pruning,
            cfg.error_bound,
            cfg.seed
        );
        rows.push_back(m);
        if (!has_best || m.total_cost < best.total_cost) {
            best = m;
            has_best = true;
        }
        cout << fixed << setprecision(4)
             << "plan " << name
             << ": total_cost=" << m.total_cost
             << ", comp=" << m.total_comp
             << ", comm=" << m.total_comm
             << ", imbalance=" << m.imbalance
             << ", qps=" << setprecision(2) << m.qps
             << ", recall@k=" << setprecision(4) << m.recall_at_k
             << "\n";
    }
    require(!rows.empty(), "no plan evaluated");
    write_plan_results_csv(fs::path(cfg.output_dir) / "quantized_plan_results.csv", rows);
    write_best_plan_json(fs::path(cfg.output_dir) / "best_plan.json", best);
    cout << "evaluate done: best plan=" << best.plan << " total_cost=" << best.total_cost << "\n";
}

static void stage_final(const Config& cfg) {
    fs::create_directories(cfg.output_dir);
    auto queries = load_queries_bin(fs::path(cfg.output_dir) / "queries.bin");
    auto gt = load_gt_bin(fs::path(cfg.output_dir) / "gt_topk.bin");
    BestPlan bp = read_best_plan_json(fs::path(cfg.output_dir) / "best_plan.json");

    QuantizedStoragePaths storage_paths = make_quantized_storage_paths(fs::path(cfg.output_dir));
    QuantizedResidualBase qb = ensure_quantized_storage(cfg, storage_paths);
    MatrixF centroids = read_fvecs(storage_paths.centroid_file);
    auto reps = compute_representative_vectors_by_centroid(qb, centroids.rows);
    auto base_centroid_parts = build_base_centroid_partitions(qb, centroids.rows);

    PlanMetrics m = run_plan(
        bp.plan,
        qb,
        centroids,
        reps,
        base_centroid_parts,
        queries,
        gt,
        bp.dim_parts,
        bp.vec_parts,
        cfg.topk,
        cfg.alpha,
        "fixed",
        cfg.comm_weight,
        cfg.prewarm_size,
        cfg.nprobe,
        cfg.enable_pruning,
        cfg.error_bound,
        cfg.seed
    );
    write_final_metrics_json(
        fs::path(cfg.output_dir) / "quantized_final_metrics.json",
        m,
        cfg.error_bound,
        cfg.db_keep_ratio
    );
    cout << fixed << setprecision(2)
         << "final done: plan=" << m.plan
         << " qps=" << m.qps
         << " recall@k=" << setprecision(4) << m.recall_at_k
         << " comp=" << setprecision(4) << m.total_comp
         << " comm=" << m.total_comm
         << " imbalance=" << m.imbalance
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
        cerr << "usage: ./harmony_residual_quantized_pipeline_cpp <prepare|evaluate|final|all> [options]\n";
        return 1;
    }
}
