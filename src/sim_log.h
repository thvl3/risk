#pragma once
#include <cstdio>
#include <cstdint>
#include <vector>
#include <string>
#include <ctime>
#include <cstring>

// ─── JSONL Event Logger ─────────────────────────────────────────────────────

class SimLogger {
public:
    SimLogger() : _file(nullptr) {}
    ~SimLogger() { close(); }

    bool open() {
        if (_file) close();
        time_t now = time(nullptr);
        struct tm* t = localtime(&now);
        char path[128];
        snprintf(path, sizeof(path), "logs/sim_log_%04d%02d%02d_%02d%02d%02d.jsonl",
                 t->tm_year + 1900, t->tm_mon + 1, t->tm_mday,
                 t->tm_hour, t->tm_min, t->tm_sec);
        _file = fopen(path, "w");
        if (_file) fprintf(stderr, "SimLogger: events → %s\n", path);
        else       fprintf(stderr, "SimLogger: failed to open %s\n", path);
        return _file != nullptr;
    }

    void close() {
        flush();
        if (_file) { fclose(_file); _file = nullptr; }
    }

    void log(const char* jsonLine) {
        if (!_file) return;
        _buf.emplace_back(jsonLine);
        if (_buf.size() >= 4096) flush();
    }

    void flush() {
        if (!_file || _buf.empty()) return;
        for (const auto& s : _buf) fputs(s.c_str(), _file);
        fflush(_file);
        _buf.clear();
    }

private:
    FILE* _file;
    std::vector<std::string> _buf;
};

// ─── Binary Trace Format ────────────────────────────────────────────────────
// Compact per-entity per-frame records for offline analysis.
//
// File layout:
//   TraceHeader (64 bytes)
//   Repeating:
//     TraceFrameHeader (16 bytes)
//     TraceEntityRecord[entity_count] (48 bytes each)

#pragma pack(push, 1)

struct TraceHeader {
    char     magic[8];        // "SIMTRACE"
    uint32_t version;         // 1
    float    worldSize;
    float    maxSpeed;
    uint32_t genomeFloats;
    uint32_t nnWeights;
    uint32_t traceInterval;   // frames between trace writes
    uint8_t  reserved[32];    // pad to 64 bytes total
};

struct TraceFrameHeader {
    uint32_t frameNumber;
    uint32_t entityCount;
    float    dt;
    float    time;
};  // 16 bytes

struct TraceEntityRecord {
    uint32_t id;
    float    posX, posY;
    float    velX, velY;
    float    energy;
    float    age;
    uint8_t  state;
    uint8_t  pad[3];
    float    nearFoodX, nearFoodY;
    float    nearMateX, nearMateY;
};  // 48 bytes

#pragma pack(pop)

class TraceWriter {
public:
    TraceWriter() : _file(nullptr) {}
    ~TraceWriter() { close(); }

    bool open(const TraceHeader& header) {
        if (_file) close();
        time_t now = time(nullptr);
        struct tm* t = localtime(&now);
        char path[128];
        snprintf(path, sizeof(path), "logs/sim_trace_%04d%02d%02d_%02d%02d%02d.bin",
                 t->tm_year + 1900, t->tm_mon + 1, t->tm_mday,
                 t->tm_hour, t->tm_min, t->tm_sec);
        _file = fopen(path, "wb");
        if (!_file) {
            fprintf(stderr, "TraceWriter: failed to open %s\n", path);
            return false;
        }
        fprintf(stderr, "TraceWriter: trace → %s\n", path);
        fwrite(&header, sizeof(TraceHeader), 1, _file);
        return true;
    }

    void close() {
        if (_file) { fflush(_file); fclose(_file); _file = nullptr; }
    }

    void writeFrame(const TraceFrameHeader& fh,
                    const TraceEntityRecord* records, uint32_t count) {
        if (!_file) return;
        fwrite(&fh, sizeof(TraceFrameHeader), 1, _file);
        fwrite(records, sizeof(TraceEntityRecord), count, _file);
    }

    void flush() {
        if (_file) fflush(_file);
    }

private:
    FILE* _file;
};

// ─── Population Stats CSV ────────────────────────────────────────────────────

class StatsWriter {
public:
    StatsWriter() : _file(nullptr) {}
    ~StatsWriter() { close(); }

    bool open() {
        if (_file) close();
        time_t now = time(nullptr);
        struct tm* t = localtime(&now);
        char path[128];
        snprintf(path, sizeof(path), "logs/sim_stats_%04d%02d%02d_%02d%02d%02d.csv",
                 t->tm_year + 1900, t->tm_mon + 1, t->tm_mday,
                 t->tm_hour, t->tm_min, t->tm_sec);
        _file = fopen(path, "w");
        if (!_file) {
            fprintf(stderr, "StatsWriter: failed to open %s\n", path);
            return false;
        }
        fprintf(stderr, "StatsWriter: stats → %s\n", path);

        // Write CSV header
        fprintf(_file, "frame,time,entity_count,pred_count,prey_count,"
            "mean_energy_pred,mean_energy_prey,median_energy_pred,median_energy_prey,"
            "max_energy_pred,max_energy_prey,"
            "mean_lifespan_dead,death_count,birth_count,active_food");
        for (int i = 0; i < 15; i++) fprintf(_file, ",input_gate_mean_%d", i);
        for (int i = 0; i < 15; i++) fprintf(_file, ",input_gate_std_%d", i);
        for (int i = 0; i < 16; i++) fprintf(_file, ",hidden_gate_mean_%d", i);
        for (int i = 0; i < 16; i++) fprintf(_file, ",hidden_gate_std_%d", i);
        fprintf(_file, ",mean_food_scent");
        for (int i = 0; i < 20; i++) fprintf(_file, ",genetic_div_%d", i);
        fprintf(_file, "\n");
        fflush(_file);
        return true;
    }

    void close() {
        if (_file) { fflush(_file); fclose(_file); _file = nullptr; }
    }

    void writeRow(const char* csvLine) {
        if (!_file) return;
        fputs(csvLine, _file);
        fflush(_file);
    }

private:
    FILE* _file;
};

// ─── Genome Hash ────────────────────────────────────────────────────────────

// FNV-1a hash of neural net weights for genome identity
inline uint32_t genomeHash(const float* genome, uint32_t nWeights) {
    uint32_t h = 0x811c9dc5u;
    const uint8_t* bytes = (const uint8_t*)genome;
    uint32_t len = nWeights * sizeof(float);
    for (uint32_t i = 0; i < len; i++) {
        h ^= bytes[i];
        h *= 0x01000193u;
    }
    return h;
}
