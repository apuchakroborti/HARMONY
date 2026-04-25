#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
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
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace std;
namespace fs = std::filesystem;

static float half_bits_to_float(uint16_t h);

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

struct ResidualBase {
    int rows = 0;
    int cols = 0;
    vector<uint16_t> value_fp16;
    vector<int16_t> centroid_id;
    uint64_t original_fp_bytes = 0;
    uint64_t centroid_vector_bytes = 0;
    uint64_t residual_value_bytes = 0;
    uint64_t centroid_id_bytes = 0;
    uint64_t original_total_bytes = 0;
    uint64_t residual_total_bytes = 0;
    int original_bits_per_dim = 32;
    int residual_bits_per_dim = 16;

    float value_at(int row, int col) const {
        return half_bits_to_float(value_fp16[static_cast<size_t>(row) * cols + col]);
    }
};

struct ResidualStoragePaths {
    fs::path storage_dir;
    fs::path residual_file;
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
    string stage = "final";
    string dataset_dir = "/home/achakroborti1/ann-benchmark/forked_RaBitQ/RaBitQ/data/cifar60k";
    string output_dir = "outputs/harmony_residual_exact_cpp";
    int topk = 100;
    int nq = 1;
    int seed = 42;
    int num_workers = 8;
    double alpha = 1e-6;
    double comm_weight = 1.0;
    int prewarm_size = 256;
    int nprobe = 4;
    bool enable_pruning = false;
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
    vector<float> query_residual;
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
    uint64_t residual_value_bytes = 0;
    uint64_t centroid_id_bytes = 0;
    uint64_t original_total_bytes = 0;
    uint64_t residual_total_bytes = 0;
    int original_bits_per_dim = 32;
    int residual_bits_per_dim = 16;
    double residual_storage_ratio = 0.0;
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

static float l2_sq(const float* a, const float* b, int dim) {
    float s = 0.0f;
    for (int i = 0; i < dim; ++i) {
        float d = a[i] - b[i];
        s += d * d;
    }
    return s;
}

static uint32_t float_to_bits(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, sizeof(uint32_t));
    return u;
}

static float bits_to_float(uint32_t u) {
    float x = 0.0f;
    memcpy(&x, &u, sizeof(uint32_t));
    return x;
}

static uint16_t float_to_half_bits(float x) {
    uint32_t bits = float_to_bits(x);
    uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t mantissa = bits & 0x007fffffu;
    int exp = static_cast<int>((bits >> 23) & 0xffu) - 127 + 15;

    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mantissa = (mantissa | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mantissa + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mantissa + 0x00001000u) >> 13));
}

static float half_bits_to_float(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mantissa = h & 0x03ffu;

    if (exp == 0) {
        if (mantissa == 0) return bits_to_float(sign);
        while ((mantissa & 0x0400u) == 0) {
            mantissa <<= 1;
            exp--;
        }
        exp++;
        mantissa &= 0x03ffu;
    } else if (exp == 31) {
        return bits_to_float(sign | 0x7f800000u | (mantissa << 13));
    }

    exp = exp + (127 - 15);
    uint32_t bits = sign | (exp << 23) | (mantissa << 13);
    return bits_to_float(bits);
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

static ResidualBase build_residual_base(const MatrixF& base,
                                        const MatrixF& centroids,
                                        const MatrixI& cluster_ids) {
    ResidualBase rb;
    rb.rows = base.rows;
    rb.cols = base.cols;
    rb.value_fp16.resize(static_cast<size_t>(base.rows) * base.cols, 0u);
    rb.centroid_id.resize(base.rows, 0);

    int known = min(base.rows, cluster_ids.rows);
    for (int i = 0; i < base.rows; ++i) {
        int cid = (i < known) ? cluster_ids.data[static_cast<size_t>(i) * cluster_ids.cols] : (i % centroids.rows);
        if (cid < 0 || cid >= centroids.rows) cid = i % centroids.rows;
        rb.centroid_id[i] = static_cast<int16_t>(cid);

        const float* x = base.row_ptr(i);
        const float* c = centroids.row_ptr(cid);
        for (int d = 0; d < base.cols; ++d) {
            size_t idx = static_cast<size_t>(i) * base.cols + d;
            rb.value_fp16[idx] = float_to_half_bits(x[d] - c[d]);
        }
    }
    return rb;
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

static void write_u16_matrix_bin(const fs::path& p, int rows, int cols, const vector<uint16_t>& data) {
    ofstream out(p, ios::binary);
    require(out.good(), "cannot write fp16 residuals: " + p.string());
    int32_t r = rows;
    int32_t c = cols;
    out.write(reinterpret_cast<const char*>(&r), sizeof(int32_t));
    out.write(reinterpret_cast<const char*>(&c), sizeof(int32_t));
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<streamsize>(data.size() * sizeof(uint16_t)));
}

static ResidualBase load_residual_base(const fs::path& residual_file,
                                       const fs::path& centroid_file,
                                       const fs::path& cluster_label_file,
                                       const fs::path& base_file) {
    MatrixF centroids = read_fvecs(centroid_file);
    MatrixI cluster_ids = read_ivecs(cluster_label_file);

    ifstream in(residual_file, ios::binary);
    require(in.good(), "cannot read fp16 residuals: " + residual_file.string());
    int32_t rows = 0;
    int32_t cols = 0;
    in.read(reinterpret_cast<char*>(&rows), sizeof(int32_t));
    in.read(reinterpret_cast<char*>(&cols), sizeof(int32_t));
    require(rows > 0 && cols > 0, "invalid residual header: " + residual_file.string());

    ResidualBase rb;
    rb.rows = rows;
    rb.cols = cols;
    rb.value_fp16.resize(static_cast<size_t>(rows) * cols);
    in.read(reinterpret_cast<char*>(rb.value_fp16.data()), static_cast<streamsize>(rb.value_fp16.size() * sizeof(uint16_t)));
    require(in.good(), "corrupt residual file: " + residual_file.string());

    rb.centroid_id.resize(rows, 0);
    int known = min(rows, cluster_ids.rows);
    for (int i = 0; i < rows; ++i) {
        int cid = (i < known) ? cluster_ids.data[static_cast<size_t>(i) * cluster_ids.cols] : (i % centroids.rows);
        if (cid < 0 || cid >= centroids.rows) cid = i % centroids.rows;
        rb.centroid_id[i] = static_cast<int16_t>(cid);
    }

    rb.original_fp_bytes = fs::file_size(base_file);
    rb.centroid_vector_bytes = fs::file_size(centroid_file);
    rb.residual_value_bytes = fs::file_size(residual_file);
    rb.centroid_id_bytes = fs::file_size(cluster_label_file);
    rb.original_total_bytes = rb.original_fp_bytes + rb.centroid_vector_bytes + rb.centroid_id_bytes;
    rb.residual_total_bytes = rb.residual_value_bytes + rb.centroid_vector_bytes + rb.centroid_id_bytes;
    return rb;
}

static void write_residual_storage_manifest(const fs::path& p,
                                            const fs::path& base_file,
                                            const fs::path& centroid_file,
                                            const fs::path& cluster_label_file,
                                            const fs::path& residual_file,
                                            const ResidualBase& rb) {
    ofstream out(p);
    require(out.good(), "cannot write residual storage manifest: " + p.string());
    out << "{\n";
    out << "  \"base_file\": \"" << base_file.string() << "\",\n";
    out << "  \"centroid_file\": \"" << centroid_file.string() << "\",\n";
    out << "  \"cluster_label_file\": \"" << cluster_label_file.string() << "\",\n";
    out << "  \"residual_file\": \"" << residual_file.string() << "\",\n";
    out << "  \"original_fp_bytes\": " << rb.original_fp_bytes << ",\n";
    out << "  \"centroid_vector_bytes\": " << rb.centroid_vector_bytes << ",\n";
    out << "  \"centroid_id_bytes\": " << rb.centroid_id_bytes << ",\n";
    out << "  \"residual_value_bytes\": " << rb.residual_value_bytes << ",\n";
    out << "  \"original_total_bytes\": " << rb.original_total_bytes << ",\n";
    out << "  \"residual_total_bytes\": " << rb.residual_total_bytes << "\n";
    out << "}\n";
}

static ResidualStoragePaths make_residual_storage_paths(const fs::path& output_dir) {
    ResidualStoragePaths paths;
    paths.storage_dir = resolve_shared_storage_dir(output_dir, "residual_exact");
    paths.residual_file = paths.storage_dir / "residuals_fp16.bin";
    paths.centroid_file = paths.storage_dir / "centroids.fvecs";
    paths.cluster_label_file = paths.storage_dir / "cluster_labels.ivecs";
    paths.manifest_file = paths.storage_dir / "storage_manifest.json";
    return paths;
}

static ResidualBase ensure_residual_storage(const Config& cfg, const ResidualStoragePaths& paths) {
    fs::create_directories(paths.storage_dir);
    fs::path base_file = fs::path(cfg.dataset_dir) / "cifar60k_base.fvecs";
    fs::path centroid_src = fs::path(cfg.dataset_dir) / "cifar60k_centroid_128.fvecs";
    fs::path cluster_src = fs::path(cfg.dataset_dir) / "cifar60k_cluster_id_128.ivecs";

    if (fs::exists(paths.residual_file) && fs::exists(paths.centroid_file) && fs::exists(paths.cluster_label_file)) {
        return load_residual_base(paths.residual_file, paths.centroid_file, paths.cluster_label_file, base_file);
    }

    MatrixF base = read_fvecs(base_file);
    MatrixF centroids = read_fvecs(centroid_src);
    MatrixI cluster_ids = read_ivecs(cluster_src);
    ResidualBase rb = build_residual_base(base, centroids, cluster_ids);

    copy_file_once(centroid_src, paths.centroid_file);
    copy_file_once(cluster_src, paths.cluster_label_file);
    write_u16_matrix_bin(paths.residual_file, rb.rows, rb.cols, rb.value_fp16);

    rb.original_fp_bytes = fs::file_size(base_file);
    rb.centroid_vector_bytes = fs::file_size(paths.centroid_file);
    rb.residual_value_bytes = fs::file_size(paths.residual_file);
    rb.centroid_id_bytes = fs::file_size(paths.cluster_label_file);
    rb.original_total_bytes = rb.original_fp_bytes + rb.centroid_vector_bytes + rb.centroid_id_bytes;
    rb.residual_total_bytes = rb.residual_value_bytes + rb.centroid_vector_bytes + rb.centroid_id_bytes;
    write_residual_storage_manifest(paths.manifest_file, base_file, paths.centroid_file, paths.cluster_label_file, paths.residual_file, rb);
    return rb;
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

static vector<vector<int>> build_base_centroid_partitions(const ResidualBase& rb, int centroid_count) {
    vector<vector<int>> parts(centroid_count);
    for (int i = 0; i < rb.rows; ++i) {
        int cid = rb.centroid_id[i];
        if (cid < 0 || cid >= centroid_count) cid = i % centroid_count;
        parts[cid].push_back(i);
    }
    return parts;
}

static vector<int> build_centroid_to_vec_part_equal_split(int centroid_count, int vec_parts) {
    auto ranges = split_ranges(centroid_count, vec_parts);
    vector<int> out(centroid_count, 0);
    for (int v = 0; v < vec_parts; ++v) {
        for (int c = ranges[v].first; c < ranges[v].second; ++c) out[c] = v;
    }
    return out;
}

static vector<int> compute_representative_vectors_by_centroid(const ResidualBase& rb,
                                                              int centroid_count) {
    vector<int> reps(centroid_count, 0);
    vector<float> best_norm(centroid_count, numeric_limits<float>::infinity());
    for (int bid = 0; bid < rb.rows; ++bid) {
        int cid = rb.centroid_id[bid];
        if (cid < 0 || cid >= centroid_count) continue;
        float norm = 0.0f;
        for (int d = 0; d < rb.cols; ++d) {
            float v = rb.value_at(bid, d);
            norm += v * v;
        }
        if (norm < best_norm[cid]) {
            best_norm[cid] = norm;
            reps[cid] = bid;
        }
    }
    return reps;
}

static void build_query_residual(const vector<float>& query,
                                 const float* centroid,
                                 vector<float>& out_residual) {
    int dim = static_cast<int>(query.size());
    out_residual.resize(dim);
    for (int d = 0; d < dim; ++d) {
        out_residual[d] = query[d] - centroid[d];
    }
}

static float residual_distance_for_vector(const ResidualBase& rb,
                                          int bid,
                                          const vector<float>& qresidual) {
    float dist = 0.0f;
    for (int d = 0; d < rb.cols; ++d) {
        float diff = rb.value_at(bid, d) - qresidual[d];
        dist += diff * diff;
    }
    return dist;
}

static vector<float> prewarm_thresholds_per_query(const vector<vector<float>>& queries,
                                                  const MatrixF& centroids,
                                                  const ResidualBase& rb,
                                                  const vector<int>& representative_ids,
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

        vector<float> qresidual;
        for (int bid : representative_ids) {
            int cid = rb.centroid_id[bid];
            build_query_residual(queries[qid], centroids.row_ptr(cid), qresidual);
            heap_insert(residual_distance_for_vector(rb, bid, qresidual));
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
           const ResidualBase* rb,
           SafeQueue<QueryMessage>* in_q,
           vector<SafeQueue<QueryMessage>>* all_q,
           SafeQueue<QueryResult>* out_q,
           vector<double>* node_load,
           mutex* node_load_mtx)
        : node_id_(node_id),
          dim_start_(dim_start),
          dim_end_(dim_end),
          topk_(topk),
          rb_(rb),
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
    const ResidualBase* rb_;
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
        for (size_t i = 0; i < msg.candidate_ids.size(); ++i) {
            int bid = msg.candidate_ids[i];
            int slot = msg.candidate_slots[i];
            size_t qoff = static_cast<size_t>(slot) * msg.query_dim;
            float partial = 0.0f;
            for (int d = dim_start_; d < dim_end_; ++d) {
                float diff = rb_->value_at(bid, d) - msg.query_residual[qoff + d];
                partial += diff * diff;
            }
            msg.partial_dists[i] += partial;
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

static PlanMetrics run_plan(const ResidualBase& rb,
                            const MatrixF& centroids,
                            const vector<int>& representative_ids,
                            const vector<vector<float>>& queries,
                            const vector<vector<int>>& gt_topk,
                            int dim_parts,
                            int vec_parts,
                            int topk,
                            double alpha,
                            const string& alpha_profile,
                            double comm_weight,
                            int nprobe,
                            bool enable_pruning) {
    int n_workers = dim_parts * vec_parts;
    auto dim_ranges = split_ranges(rb.cols, dim_parts);
    auto centroid_to_vec_part = build_centroid_to_vec_part_equal_split(centroids.rows, vec_parts);
    auto base_centroid_parts = build_base_centroid_partitions(rb, centroids.rows);
    auto q2c_dists = compute_query_centroid_distances(queries, centroids);

    auto thresholds = prewarm_thresholds_per_query(queries, centroids, rb, representative_ids, topk);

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
                &rb,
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
        partial_sort(cids.begin(), cids.begin() + probe_centroids, cids.end(),
                     [&](int a, int b) { return q2c_dists[qid][a] < q2c_dists[qid][b]; });

        vector<float> query_residual_flat(static_cast<size_t>(probe_centroids) * rb.cols, 0.0f);
        for (int slot = 0; slot < probe_centroids; ++slot) {
            vector<float> qresidual;
            build_query_residual(queries[qid], centroids.row_ptr(cids[slot]), qresidual);
            copy(qresidual.begin(), qresidual.end(), query_residual_flat.begin() + static_cast<size_t>(slot) * rb.cols);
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
            msg.query_residual = query_residual_flat;
            msg.query_dim = rb.cols;
            msg.threshold = enable_pruning ? thresholds[qid] : numeric_limits<float>::infinity();
            msg.enable_pruning = enable_pruning;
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
    m.plan = "D" + to_string(dim_parts) + "_V" + to_string(vec_parts);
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
    m.original_fp_bytes = rb.original_fp_bytes;
    m.centroid_vector_bytes = rb.centroid_vector_bytes;
    m.residual_value_bytes = rb.residual_value_bytes;
    m.centroid_id_bytes = rb.centroid_id_bytes;
    m.original_total_bytes = rb.original_total_bytes;
    m.residual_total_bytes = rb.residual_total_bytes;
    m.original_bits_per_dim = rb.original_bits_per_dim;
    m.residual_bits_per_dim = rb.residual_bits_per_dim;
    m.residual_storage_ratio = rb.original_total_bytes == 0 ? 0.0
        : static_cast<double>(rb.residual_total_bytes) / static_cast<double>(rb.original_total_bytes);
    m.node_comp_load = std::move(node_comp_load);
    return m;
}

static void write_final_metrics_json(const fs::path& p, const PlanMetrics& m) {
    ofstream out(p);
    require(out.good(), "cannot write final metrics: " + p.string());
    out << "{\n";
    out << "  \"plan\": \"" << m.plan << "\",\n";
    out << "  \"dim_parts\": " << m.dim_parts << ",\n";
    out << "  \"vec_parts\": " << m.vec_parts << ",\n";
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
    out << "  \"residual_value_bytes\": " << m.residual_value_bytes << ",\n";
    out << "  \"centroid_id_bytes\": " << m.centroid_id_bytes << ",\n";
    out << "  \"original_total_bytes\": " << m.original_total_bytes << ",\n";
    out << "  \"residual_total_bytes\": " << m.residual_total_bytes << ",\n";
    out << "  \"original_bits_per_dim\": " << m.original_bits_per_dim << ",\n";
    out << "  \"residual_bits_per_dim\": " << m.residual_bits_per_dim << ",\n";
    out << "  \"residual_storage_ratio\": " << m.residual_storage_ratio << "\n";
    out << "}\n";
}

static Config parse_args(int argc, char** argv) {
    Config cfg;
    if (argc >= 2) {
        string s = argv[1];
        if (s == "final") cfg.stage = s;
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
        else throw runtime_error("unknown arg: " + a);
    }
    require(cfg.topk > 0 && cfg.nq > 0, "topk and nq must be > 0");
    return cfg;
}

static void stage_final(const Config& cfg) {
    fs::create_directories(cfg.output_dir);
    auto queries = load_queries_bin(fs::path(cfg.output_dir) / "queries.bin");
    auto gt = load_gt_bin(fs::path(cfg.output_dir) / "gt_topk.bin");
    BestPlan bp = read_best_plan_json(fs::path(cfg.output_dir) / "best_plan.json");
    ResidualStoragePaths storage_paths = make_residual_storage_paths(fs::path(cfg.output_dir));
    ResidualBase rb = ensure_residual_storage(cfg, storage_paths);
    MatrixF centroids = read_fvecs(storage_paths.centroid_file);
    auto representative_ids = compute_representative_vectors_by_centroid(rb, centroids.rows);
    PlanMetrics m = run_plan(
        rb,
        centroids,
        representative_ids,
        queries,
        gt,
        bp.dim_parts,
        bp.vec_parts,
        cfg.topk,
        cfg.alpha,
        bp.alpha_profile,
        cfg.comm_weight,
        cfg.nprobe,
        cfg.enable_pruning
    );
    write_final_metrics_json(fs::path(cfg.output_dir) / "residual_final_metrics.json", m);
    cout << fixed << setprecision(2)
         << "final done: plan=" << m.plan
         << " qps=" << m.qps
         << " recall@k=" << setprecision(4) << m.recall_at_k
         << " comp=" << setprecision(4) << m.total_comp
         << " comm=" << m.total_comm
         << " imbalance=" << m.imbalance
         << " residual_ratio=" << setprecision(6) << m.residual_storage_ratio
         << "\n";
}

int main(int argc, char** argv) {
    try {
        Config cfg = parse_args(argc, argv);
        if (cfg.stage == "final") {
            stage_final(cfg);
            return 0;
        }
        throw runtime_error("only final stage is supported");
    } catch (const exception& e) {
        cerr << "error: " << e.what() << "\n";
        cerr << "usage: ./harmony_residual_exact_pipeline_cpp final [options]\n";
        return 1;
    }
}
