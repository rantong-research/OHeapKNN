// Standalone offline dealer for additive shares in Z/(2^64). Linux, C++17.
// The dealer sees both shares. Run it only inside the trusted offline boundary.
#include <openssl/crypto.h>
#include <openssl/rand.h>
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using Word = std::uint64_t;
using Clock = std::chrono::steady_clock;
constexpr std::size_t CHUNK = 8192;

class Buffer {
    std::vector<Word> words_;
public:
    explicit Buffer(std::size_t n) : words_(n) {}
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Word* data() { return words_.data(); }
    ~Buffer() { OPENSSL_cleanse(words_.data(), words_.size()*sizeof(Word)); }
};

[[noreturn]] static void io_error(const char* op) {
    int e = errno;
    throw std::runtime_error(std::string(op) + ": " + std::strerror(e));
}

class File {
    int fd_ = -1;
public:
    File() = default;
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    void create(const fs::path& path) {
        fd_ = ::open(path.c_str(), O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC, 0600);
        if (fd_ < 0) io_error("create file");
    }
    void append(const void* buf, std::size_t len) {
        auto p = static_cast<const unsigned char*>(buf);
        while (len) {
            auto done = ::write(fd_, p, len);
            if (done < 0 && errno == EINTR) continue;
            if (done < 0) io_error("write");
            if (done == 0) throw std::runtime_error("short write");
            p += done;
            len -= static_cast<std::size_t>(done);
        }
    }
    void finish() {
        if (::fsync(fd_) != 0) io_error("fsync");
        const int old = fd_;
        fd_ = -1;
        if (::close(old) != 0) io_error("close");
    }
    ~File() { if (fd_ >= 0) ::close(fd_); }
};

static Word parse_count(std::string_view s, unsigned width) {
    Word v = 0;
    const auto result = std::from_chars(s.data(), s.data()+s.size(), v);
    if (result.ec != std::errc{} || result.ptr != s.data()+s.size() || !v ||
        v > std::numeric_limits<Word>::max() / (2*width*sizeof(Word)))
        throw std::runtime_error("invalid or overflowing record count");
    return v;
}

// Uniform, independent input shares. Choose one random output share;
// its complement makes the reconstructed result exact in the ring.
static void generate(bool triples, std::size_t n, Word* rnd, Word* p, Word* q) {
    const auto bytes = (triples ? 5u : 3u)*n*sizeof(Word);
    if (RAND_priv_bytes(reinterpret_cast<unsigned char*>(rnd), static_cast<int>(bytes)) != 1)
        throw std::runtime_error("randomness unavailable");
    if (triples) {
        for (std::size_t i=0; i<n; ++i, rnd+=5, p+=3, q+=3) {
            p[0]=rnd[0]; q[0]=rnd[1]; p[1]=rnd[2]; q[1]=rnd[3]; p[2]=rnd[4];
            q[2]=(p[0]+q[0])*(p[1]+q[1])-p[2];
        }
    } else {
        for (std::size_t i=0; i<n; ++i, rnd+=3, p+=2, q+=2) {
            p[0]=rnd[0]; q[0]=rnd[1]; p[1]=rnd[2];
            const Word r=p[0]+q[0];
            q[1]=r*r-p[1];
        }
    }
}

static double elapsed(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now()-t).count();
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: dealer triples|squares COUNT NEW_PRIVATE_DIRECTORY|--bench\n";
        return 2;
    }
    fs::path dir;
    bool created=false;
    try {
        const std::string kind=argv[1];
        if (kind!="triples" && kind!="squares") throw std::runtime_error("unknown record type");
        const bool triples=kind=="triples", bench=std::string_view(argv[3])=="--bench";
        const unsigned width=triples ? 3 : 2;
        const Word count=parse_count(argv[2],width);
        const Word one=count*width*sizeof(Word);
        const std::uint16_t endian=1;
        if (*reinterpret_cast<const unsigned char*>(&endian)!=1)
            throw std::runtime_error("little-endian host required");
        if (!bench && argv[3][0]=='-') throw std::runtime_error("invalid option or path");
        const auto start=Clock::now();
        File p0,p1;
        if (!bench) {
            dir=argv[3];
            ::umask(0077);
            if (::mkdir(dir.c_str(),0700)!=0) io_error("create new directory");
            created=true;
            for (const char* sub: {"p0","p1"})
                if (::mkdir((dir/sub).c_str(),0700)!=0) io_error("create party directory");
            p0.create(dir/"p0"/"shares.bin");
            p1.create(dir/"p1"/"shares.bin");
        }
        const auto cap=static_cast<std::size_t>(std::min<Word>(CHUNK,count));
        Buffer rnd(cap*(triples?5u:3u)), left(cap*width), right(cap*width);
        double gen=0;
        for (Word done=0; done<count;) {
            const auto n=static_cast<std::size_t>(std::min<Word>(cap,count-done));
            const auto t=Clock::now();
            generate(triples,n,rnd.data(),left.data(),right.data());
            gen+=elapsed(t);
            if (!bench) {
                p0.append(left.data(),n*width*sizeof(Word));
                p1.append(right.data(),n*width*sizeof(Word));
            }
            done+=n;
        }
        if (!bench) {
            p0.finish(); p1.finish();
            const std::string meta="oheap-dealer-v1 "+kind+" "+std::to_string(count)+" u64le\n";
            File ready;
            ready.create(dir/"READY");
            ready.append(meta.data(),meta.size());
            ready.finish();
        }
        const double wall=elapsed(start);
        std::cout << std::setprecision(12)
                  << "{\"kind\":\"" << kind << "\",\"mode\":\"" << (bench?"memory":"files")
                  << "\",\"records\":" << count << ",\"payload_bytes_per_party\":" << one
                  << ",\"payload_bytes_total\":" << 2*one << ",\"generation_s\":" << gen
                  << ",\"wall_s\":" << wall << "}\n";
        return 0;
    } catch (const std::exception& e) {
        if (created) {
            std::error_code ec;
            fs::remove_all(dir,ec);
            if (ec) std::cerr << "Discard the incomplete private output directory.\n";
        }
        std::cerr << "dealer: " << e.what() << "\n";
        return 1;
    }
}
