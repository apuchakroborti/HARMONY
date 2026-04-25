#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <queue>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace std;

/*
    ============================================================
    Thread-safe queue
    ============================================================
*/
template <typename T>
class SafeQueue {
private:
    queue<T> q_;
    mutable mutex mtx_;
    condition_variable cv_;

public:
    void push(const T& item) {
        {
            lock_guard<mutex> lock(mtx_);
            q_.push(item);
        }
        cv_.notify_one();
    }

    void push(T&& item) {
        {
            lock_guard<mutex> lock(mtx_);
            q_.push(std::move(item));
        }
        cv_.notify_one();
    }

    T pop() {
        unique_lock<mutex> lock(mtx_);
        cv_.wait(lock, [this]() { return !q_.empty(); });
        T item = std::move(q_.front());
        q_.pop();
        return item;
    }
};

/*
    ============================================================
    Utility printing
    ============================================================
*/
void print_vector_head(const vector<float>& v, size_t max_elems = 8) {
    cout << "[";
    size_t n = min(v.size(), max_elems);
    for (size_t i = 0; i < n; ++i) {
        cout << fixed << setprecision(3) << v[i];
        if (i + 1 < n) cout << ", ";
    }
    if (v.size() > max_elems) cout << ", ...";
    cout << "]";
}

void print_topk(const vector<pair<int, float>>& topk) {
    cout << "Top-k results:\n";
    for (size_t i = 0; i < topk.size(); ++i) {
        cout << "  rank " << (i + 1)
             << " -> vector_id=" << topk[i].first
             << ", distance=" << fixed << setprecision(6) << topk[i].second
             << "\n";
    }
}

/*
    ============================================================
    Message passed through queues
    ============================================================
*/
struct QueryMessage {
    int query_id = -1;
    bool stop = false;

    // Full query vector
    vector<float> query;

    // Partial or total distances to every database vector
    vector<float> partial_distances;

    // Timing
    chrono::steady_clock::time_point start_time;
};

/*
    ============================================================
    Worker node
    Each node stores only a slice of dimensions [dim_start, dim_end)
    for every database vector.
    ============================================================
*/
class WorkerNode {
private:
    int node_id_;
    int dim_start_;
    int dim_end_;
    int num_base_;
    int topk_;

    // local shard: local_db_[i] contains only dimensions [dim_start_, dim_end_)
    vector<vector<float>> local_db_;

    SafeQueue<QueryMessage>& input_queue_;
    SafeQueue<QueryMessage>* output_queue_;

    thread worker_thread_;

public:
    WorkerNode(
        int node_id,
        int dim_start,
        int dim_end,
        const vector<vector<float>>& full_db,
        int topk,
        SafeQueue<QueryMessage>& input_queue,
        SafeQueue<QueryMessage>* output_queue)
        : node_id_(node_id),
          dim_start_(dim_start),
          dim_end_(dim_end),
          num_base_(static_cast<int>(full_db.size())),
          topk_(topk),
          input_queue_(input_queue),
          output_queue_(output_queue) {
        build_local_shard(full_db);
    }

    void start() {
        worker_thread_ = thread(&WorkerNode::run, this);
    }

    void join() {
        if (worker_thread_.joinable()) {
            worker_thread_.join();
        }
    }

private:
    void build_local_shard(const vector<vector<float>>& full_db) {
        const int local_dim = dim_end_ - dim_start_;
        local_db_.resize(full_db.size(), vector<float>(local_dim, 0.0f));

        for (size_t i = 0; i < full_db.size(); ++i) {
            for (int d = dim_start_; d < dim_end_; ++d) {
                local_db_[i][d - dim_start_] = full_db[i][d];
            }
        }
    }

    void run() {
        while (true) {
            QueryMessage msg = input_queue_.pop();

            if (msg.stop) {
                cout << "Worker " << node_id_ << " received stop signal.\n";
                if (output_queue_ != nullptr) {
                    output_queue_->push(std::move(msg));
                }
                break;
            }

            process_query(msg);

            if (output_queue_ != nullptr) {
                output_queue_->push(std::move(msg));
            } else {
                finalize_and_print(msg);
            }
        }
    }

    void process_query(QueryMessage& msg) {
        const int local_dim = dim_end_ - dim_start_;

        if (msg.partial_distances.empty()) {
            msg.partial_distances.assign(num_base_, 0.0f);
        }

        // Extract local query slice
        vector<float> local_query(local_dim, 0.0f);
        for (int d = dim_start_; d < dim_end_; ++d) {
            local_query[d - dim_start_] = msg.query[d];
        }

        // Compute local partial squared L2 contribution
        for (int i = 0; i < num_base_; ++i) {
            float partial = 0.0f;
            for (int j = 0; j < local_dim; ++j) {
                float diff = local_query[j] - local_db_[i][j];
                partial += diff * diff;
            }
            msg.partial_distances[i] += partial;
        }

        cout << "Worker " << node_id_
             << " processed query " << msg.query_id
             << " for dims [" << dim_start_ << ", " << dim_end_ << ")\n";
    }

    void finalize_and_print(QueryMessage& msg) {
        vector<pair<int, float>> all_pairs;
        all_pairs.reserve(msg.partial_distances.size());

        for (size_t i = 0; i < msg.partial_distances.size(); ++i) {
            all_pairs.push_back({static_cast<int>(i), msg.partial_distances[i]});
        }

        partial_sort(
            all_pairs.begin(),
            all_pairs.begin() + min(topk_, static_cast<int>(all_pairs.size())),
            all_pairs.end(),
            [](const auto& a, const auto& b) {
                return a.second < b.second;
            });

        vector<pair<int, float>> topk_results;
        for (int i = 0; i < min(topk_, static_cast<int>(all_pairs.size())); ++i) {
            topk_results.push_back(all_pairs[i]);
        }

        auto end_time = chrono::steady_clock::now();
        auto latency_us = chrono::duration_cast<chrono::microseconds>(
            end_time - msg.start_time).count();

        cout << "\n========================================\n";
        cout << "Final node completed query " << msg.query_id << "\n";
        cout << "End-to-end latency: " << latency_us << " us\n";
        print_topk(topk_results);
        cout << "========================================\n\n";
    }
};

/*
    ============================================================
    Generate synthetic dataset
    ============================================================
*/
vector<vector<float>> generate_random_matrix(int rows, int cols, unsigned seed) {
    mt19937 rng(seed);
    uniform_real_distribution<float> dist(-1.0f, 1.0f);

    vector<vector<float>> mat(rows, vector<float>(cols, 0.0f));
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            mat[i][j] = dist(rng);
        }
    }
    return mat;
}

/*
    ============================================================
    Exact brute-force full L2 for correctness checking
    ============================================================
*/
vector<pair<int, float>> brute_force_topk(
    const vector<vector<float>>& base,
    const vector<float>& query,
    int topk) {

    vector<pair<int, float>> pairs;
    pairs.reserve(base.size());

    for (size_t i = 0; i < base.size(); ++i) {
        float dist = 0.0f;
        for (size_t d = 0; d < query.size(); ++d) {
            float diff = query[d] - base[i][d];
            dist += diff * diff;
        }
        pairs.push_back({static_cast<int>(i), dist});
    }

    partial_sort(
        pairs.begin(),
        pairs.begin() + min(topk, static_cast<int>(pairs.size())),
        pairs.end(),
        [](const auto& a, const auto& b) {
            return a.second < b.second;
        });

    pairs.resize(min(topk, static_cast<int>(pairs.size())));
    return pairs;
}

/*
    ============================================================
    Split dimensions among workers
    Example:
        dim = 10, workers = 3
        worker0 -> [0,4)
        worker1 -> [4,7)
        worker2 -> [7,10)
    ============================================================
*/
vector<pair<int, int>> split_dimensions(int dim, int num_workers) {
    vector<pair<int, int>> ranges;
    ranges.reserve(num_workers);

    int base = dim / num_workers;
    int rem = dim % num_workers;

    int start = 0;
    for (int i = 0; i < num_workers; ++i) {
        int width = base + (i < rem ? 1 : 0);
        int end = start + width;
        ranges.push_back({start, end});
        start = end;
    }
    return ranges;
}

/*
    ============================================================
    Main
    ============================================================
*/
int main() {
    // -----------------------------
    // Configuration
    // -----------------------------
    const int num_workers = 6;   // worker nodes
    const int num_base = 1000;   // database vectors
    const int num_queries = 5;   // number of queries
    const int dim = 128;         // full vector dimension
    const int topk = 5;          // top-k nearest neighbors

    cout << "Simulating distributed dimension-sharded search\n";
    cout << "Workers      : " << num_workers << "\n";
    cout << "Base vectors : " << num_base << "\n";
    cout << "Queries      : " << num_queries << "\n";
    cout << "Dimension    : " << dim << "\n";
    cout << "Top-k        : " << topk << "\n\n";

    // -----------------------------
    // Generate synthetic dataset
    // -----------------------------
    vector<vector<float>> base = generate_random_matrix(num_base, dim, 42);
    vector<vector<float>> queries = generate_random_matrix(num_queries, dim, 777);

    // -----------------------------
    // Split dimensions among nodes
    // -----------------------------
    vector<pair<int, int>> dim_ranges = split_dimensions(dim, num_workers);

    cout << "Dimension ranges per worker:\n";
    for (int i = 0; i < num_workers; ++i) {
        cout << "  Worker " << (i + 1)
             << " -> [" << dim_ranges[i].first
             << ", " << dim_ranges[i].second << ")\n";
    }
    cout << "\n";

    // -----------------------------
    // Queues: one queue per stage
    // -----------------------------
    vector<SafeQueue<QueryMessage>> queues(num_workers);

    // -----------------------------
    // Create workers
    // -----------------------------
    vector<unique_ptr<WorkerNode>> workers;
    workers.reserve(num_workers);

    for (int i = 0; i < num_workers; ++i) {
        SafeQueue<QueryMessage>& in_q = queues[i];
        SafeQueue<QueryMessage>* out_q = (i + 1 < num_workers) ? &queues[i + 1] : nullptr;

        workers.push_back(make_unique<WorkerNode>(
            i + 1,
            dim_ranges[i].first,
            dim_ranges[i].second,
            base,
            topk,
            in_q,
            out_q
        ));
    }

    // -----------------------------
    // Start workers
    // -----------------------------
    for (auto& w : workers) {
        w->start();
    }

    // -----------------------------
    // Client sends queries
    // -----------------------------
    for (int qid = 0; qid < num_queries; ++qid) {
        QueryMessage msg;
        msg.query_id = qid;
        msg.stop = false;
        msg.query = queries[qid];
        msg.start_time = chrono::steady_clock::now();

        cout << "Client sending query " << qid << " to worker 1\n";
        queues[0].push(std::move(msg));

        // Optional: small delay so output is easier to read
        this_thread::sleep_for(chrono::milliseconds(100));

        // Optional correctness check using full brute-force
        auto gt = brute_force_topk(base, queries[qid], topk);
        cout << "Ground truth for query " << qid << " (full brute-force on same machine):\n";
        print_topk(gt);
        cout << "\n";
    }

    // -----------------------------
    // Send stop signal
    // -----------------------------
    QueryMessage stop_msg;
    stop_msg.stop = true;
    queues[0].push(std::move(stop_msg));

    // -----------------------------
    // Join workers
    // -----------------------------
    for (auto& w : workers) {
        w->join();
    }

    cout << "Simulation finished.\n";
    return 0;
}