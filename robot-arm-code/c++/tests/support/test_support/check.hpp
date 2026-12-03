#pragma once
// Failure handling shared by all tests.
//
//   Checker c("LU random 6x6 double");
//   c.sample();                                      // one more sample evaluated
//   if (near_axis) { c.skip(); continue; }           // sample does not meet the test's preconditions
//   c.check(err <= tol, [&] { return test::format("sample %d: error %g > %g", i, err, tol); });
//   c.track("max residual", err);                    // running maximum, shown in the summary
//   c.tolerate("original not found", found);         // known limitation, counted
//   c.allow("original not found", 0.001);            // ... and allowed up to this rate
//   c.log("residual", "sample,err", i, err);         // CSV row for later analysis (failures only)
//   return c.summary();                              // prints, returns 1 on failure, 0 otherwise
//
// A test passes if no check failed and every tolerated limitation stayed within its allowed rate.
// Failure messages are built lazily (pass a callable), so passing checks cost nothing.
// CSV files go to $TEST_OUTPUT_DIR (default: the working directory) and are only created
// when a row is written; each file holds at most max_csv_rows rows.

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <type_traits>
#include <utility>

namespace test {

// printf-style formatting into a std::string
template<typename... Args>
std::string format(const char* fmt, Args... args)
{
    if constexpr (sizeof...(Args) == 0) {
        return std::string(fmt);
    } else {
        const int n = std::snprintf(nullptr, 0, fmt, args...);
        if (n <= 0) return {};
        std::string s(static_cast<std::size_t>(n), '\0');
        std::snprintf(s.data(), s.size() + 1, fmt, args...);
        return s;
    }
}

// CSV file with a cap on the number of rows: the first max_rows rows are written,
// further rows are only counted and reported in a trailing comment line.
class CsvLog {
    std::string path_, header_;
    std::ofstream file_;
    std::size_t max_rows_, written_ = 0, dropped_ = 0;

    template<typename C>
    void write_col(const C& col)
    {
        if constexpr (std::is_floating_point_v<C>)
            file_ << static_cast<double>(col);
        else
            file_ << col;
    }

public:
    CsvLog(std::string path, std::string header, std::size_t max_rows)
        : path_(std::move(path)), header_(std::move(header)), max_rows_(max_rows) {}
    CsvLog(const CsvLog&) = delete;
    CsvLog& operator=(const CsvLog&) = delete;

    template<typename... Cols>
    void row(const Cols&... cols)
    {
        if (written_ >= max_rows_) { ++dropped_; return; }
        if (!file_.is_open()) {
            file_.open(path_);
            file_.precision(std::numeric_limits<double>::max_digits10);
            file_ << header_ << '\n';
        }
        bool first = true;
        ((file_ << (first ? "" : ","), write_col(cols), first = false), ...);
        file_ << '\n';
        ++written_;
    }

    const std::string& path() const { return path_; }
    std::size_t written() const { return written_; }
    std::size_t dropped() const { return dropped_; }

    ~CsvLog()
    {
        if (file_.is_open() && dropped_ > 0)
            file_ << "# truncated: " << dropped_ << " further rows not written\n";
    }
};

class Checker {
    struct Limitation { std::size_t failed = 0, total = 0; double allowed = 0.0; };

    std::string label_;
    int max_print_;
    std::size_t max_csv_rows_;
    std::size_t samples_ = 0, skipped_ = 0, checks_ = 0, failures_ = 0;
    int printed_ = 0;
    std::map<std::string, double> maxima_;
    std::map<std::string, Limitation> limitations_;
    std::map<std::string, CsvLog> logs_;

    template<typename Msg>
    static std::string text_of(Msg&& msg)
    {
        if constexpr (std::is_invocable_v<Msg>) return std::string(std::forward<Msg>(msg)());
        else return std::string(std::forward<Msg>(msg));
    }

    std::string csv_path(const std::string& name) const
    {
        std::string file = label_ + "_" + name;
        for (char& ch : file)
            if (!((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9')))
                ch = '_';
        const char* dir = std::getenv("TEST_OUTPUT_DIR");
        return (dir ? std::string(dir) + "/" : std::string()) + file + ".csv";
    }

public:
    explicit Checker(std::string label, int max_print = 5, std::size_t max_csv_rows = 10000)
        : label_(std::move(label)), max_print_(max_print), max_csv_rows_(max_csv_rows) {}

    void sample() { ++samples_; }
    void skip() { ++skipped_; }

    // Records a failed check; prints the first max_print messages in full.
    // msg: a string, or a callable returning one (only called on failure).
    template<typename Msg>
    bool check(bool ok, Msg&& msg)
    {
        ++checks_;
        if (ok) return true;
        ++failures_;
        if (printed_ < max_print_)
            std::printf("  FAIL %s: %s\n", label_.c_str(), text_of(std::forward<Msg>(msg)).c_str());
        else if (printed_ == max_print_)
            std::printf("  %s: further failures not printed\n", label_.c_str());
        ++printed_;
        return false;
    }

    // Running maximum of an error measure, reported in the summary.
    void track(const std::string& name, double value)
    {
        auto [it, inserted] = maxima_.try_emplace(name, value);
        if (!inserted && value > it->second) it->second = value;
    }

    // A known limitation of the method, not a bug: counted, and allowed up to a rate set with allow().
    void tolerate(const std::string& name, bool ok)
    {
        auto& lim = limitations_[name];
        ++lim.total;
        if (!ok) ++lim.failed;
    }
    void allow(const std::string& name, double max_rate) { limitations_[name].allowed = max_rate; }

    // Appends a row to the CSV file of this check (created on first use, capped in size).
    template<typename... Cols>
    void log(const std::string& name, const std::string& header, const Cols&... cols)
    {
        auto it = logs_.find(name);
        if (it == logs_.end())
            it = logs_.try_emplace(name, csv_path(name), header, max_csv_rows_).first;
        it->second.row(cols...);
    }

    std::size_t failures() const { return failures_; }

    // Prints the summary; returns 1 if the test failed, 0 otherwise.
    int summary() const
    {
        bool failed = failures_ > 0;
        std::printf("%s: ", label_.c_str());
        if (samples_ > 0) std::printf("%zu samples, ", samples_);
        if (skipped_ > 0) std::printf("%zu skipped, ", skipped_);
        std::printf("%zu checks, %zu failures\n", checks_, failures_);
        for (const auto& [name, value] : maxima_)
            std::printf("    %s %.3g\n", name.c_str(), value);
        for (const auto& [name, lim] : limitations_) {
            const double rate = lim.total ? double(lim.failed) / double(lim.total) : 0.0;
            const bool over = rate > lim.allowed;
            failed = failed || over;
            std::printf("    %s: %zu of %zu (%.3g%%, allowed %.3g%%)%s\n", name.c_str(), lim.failed,
                        lim.total, 100.0 * rate, 100.0 * lim.allowed, over ? "  EXCEEDED" : "");
        }
        for (const auto& [name, log] : logs_)
            std::printf("    %s: %zu rows written to %s%s\n", name.c_str(), log.written(), log.path().c_str(),
                        log.dropped() ? test::format(" (%zu more not written)", log.dropped()).c_str() : "");
        if (failed) std::printf("    FAILED\n");
        return failed ? 1 : 0;
    }
};

}  // namespace test
