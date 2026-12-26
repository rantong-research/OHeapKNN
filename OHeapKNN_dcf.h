#pragma once

// Shared by the three Garnet examples. Fixed test material is for public
// inputs only. A protocol deployment needs fresh material per comparison.
#include "Math/bigint.h"
#include "Math/Z2k.hpp"
#include "Tools/random.h"
#include <chrono>
#include <fstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <cerrno>
#include <cstring>

extern long long call_evaluate_time;
extern std::chrono::duration<double> total_duration;

namespace oheap_dcf {

constexpr int bits = 64;
constexpr int lambda_bytes = 16;
constexpr const char* directory = "Player-Data/oheapknn-test-dcf-v1";

inline std::string path(const std::string& name)
{
    return std::string(directory) + "/" + name;
}

inline std::string header(const std::string& name)
{
    return "OHeapKNN-test-v1-" + std::to_string(bits) + "-" + name;
}

inline std::ifstream open_input(const std::string& name)
{
    std::ifstream in(path(name));
    std::string tag;
    if (!(in >> tag) || tag != header(name))
        throw std::runtime_error("Missing or incompatible " + path(name) +
                                 ". Generate a test set with --generate-test-dcf.");
    return in;
}

// Fail before networking on a missing, truncated, or legacy file.
inline void validate_file(const std::string& name, int count)
{
    auto in = open_input(name);
    bigint value;
    for (int i = 0; i < count; ++i)
        if (!(in >> value))
            throw std::runtime_error("Malformed or incomplete " + path(name));
    std::string extra;
    if (in >> extra || !in.eof() || in.bad())
        throw std::runtime_error("Unexpected data in " + path(name));
}

inline void validate(int party)
{
    const auto suffix = std::to_string(party);
    validate_file("k" + suffix, 1 + 4 * bits + 1);
    validate_file("r" + suffix, 1);
}

inline SignedZ2<bits> mask_share(int party)
{
    auto in = open_input("r" + std::to_string(party));
    bigint mask;
    if (!(in >> mask))
        throw std::runtime_error("Invalid DCF mask share");
    return SignedZ2<bits>(mask);
}

// Generate the two matching keys and mask shares once, outside the timer.
// A new directory prevents mixing old files with a partial regeneration.
inline void generate()
{
    if (::mkdir(directory, 0700) != 0)
        throw std::runtime_error(std::string("Cannot create ") + directory +
                                 ": " + std::strerror(errno));
    std::ofstream k0(path("k0")), k1(path("k1")), r0(path("r0")), r1(path("r1"));
    for (auto out : {&k0, &k1, &r0, &r1})
        out->exceptions(std::ios::failbit | std::ios::badbit);
    k0 << header("k0") << ' ';
    k1 << header("k1") << ' ';
    r0 << header("r0") << ' ';
    r1 << header("r1") << ' ';
    PRNG prng;
    prng.ReSeed();
    const int beta = 1;
    const int n = bits;
    octet seed[2][lambda_bytes];
    bigint s[2][2], v[2][2],  t[2][2], tmp_t[2], convert[2], tcw[2], a, scw, vcw, va, tmp, tmp1;
    prng.get(tmp, n);
    bytesFromBigint(&seed[0][0], tmp, lambda_bytes);
    k0 << tmp << " ";
    prng.get(tmp1, n);
    bytesFromBigint(&seed[1][0], tmp1, lambda_bytes);
    k1 << tmp1 << " ";
    prng.get(a, n);
    prng.get(tmp, n);
    r1 << a - tmp << " ";
    r0 << tmp << " ";
    r0.close();
    r1.close();
    tmp_t[0] = 0;
    tmp_t[1] = 1;
    int keep, lose;
    va = 0;
    // Emit one correction word per input bit, including bit zero.
    for(int i = 0; i < n; i++){
        keep = bigint(a >>( n - i - 1)).get_ui() & 1;
        lose = 1^keep;
        for(int j = 0; j < 2; j++){
            prng.SetSeed(seed[j]);
            // k is used for left and right
            for(int k = 0; k < 2; k++){
                prng.get(t[k][j], 1);
                prng.get(v[k][j], n);
                prng.get(s[k][j] ,n);
            }
        }
        scw = s[lose][0] ^ s[lose][1];
        // save convert(v0_lose) into convert[0]
        bytesFromBigint(&seed[0][0], v[lose][0], lambda_bytes);
        prng.SetSeed(seed[0]);
        prng.get(convert[0], n);
        // save convert(v1_lose) into convert[1]
        bytesFromBigint(&seed[0][0], v[lose][1], lambda_bytes);
        prng.SetSeed(seed[0]);
        prng.get(convert[1], n);
        if(tmp_t[1])
            vcw = convert[0] + va - convert[1];
        else
            vcw = convert[1] - convert[0] - va;
        //keep == 1, lose = 0，so lose = LEFT
        if(keep)
            vcw = vcw + tmp_t[1]*(-beta) + (1-tmp_t[1]) * beta;
        // save convert(v0_keep) into convert[0]
        bytesFromBigint(&seed[0][0], v[keep][0], lambda_bytes);
        prng.SetSeed(seed[0]);
        prng.get(convert[0], n);
        // save convert(v1_keep) into convert[1]
        bytesFromBigint(&seed[0][0], v[keep][1], lambda_bytes);
        prng.SetSeed(seed[0]);
        prng.get(convert[1], n);
        va = va - convert[1] + convert[0] + tmp_t[1] * (-vcw) + (1-tmp_t[1]) * vcw;
        tcw[0] = t[0][0] ^ t[0][1] ^ keep ^ 1;
        tcw[1] = t[1][0] ^ t[1][1] ^ keep;
        k0 << scw << " " << vcw << " " << tcw[0] << " " << tcw[1] << " ";
        k1 << scw << " " << vcw << " " << tcw[0] << " " << tcw[1] << " ";
        bytesFromBigint(&seed[0][0],  s[keep][0] ^ (tmp_t[0] * scw), lambda_bytes);
        bytesFromBigint(&seed[1][0],  s[keep][1] ^ (tmp_t[1] * scw), lambda_bytes);
        tmp_t[0] = t[keep][0] ^ (tmp_t[0] * tcw[keep]);
        tmp_t[1] = t[keep][1] ^ (tmp_t[1] * tcw[keep]);
    }

    prng.SetSeed(seed[0]);
    prng.get(convert[0], n);
    prng.SetSeed(seed[1]);
    prng.get(convert[1], n);
    k0 << tmp_t[1]*(-1*(convert[1] - convert[0] - va)) + (1-tmp_t[1])*(convert[1] - convert[0] - va) << " ";
    k1 << tmp_t[1]*(-1*(convert[1] - convert[0] - va)) + (1-tmp_t[1])*(convert[1] - convert[0] - va) << " ";
    k0.close();
    k1.close();
}

inline bigint evaluate(Z2<bits> x, int party)
{
    ++call_evaluate_time;
    const auto start = std::chrono::high_resolution_clock::now();
    auto k_in = open_input("k" + std::to_string(party));
    PRNG prng;
    const int n = bits, b = party;
    int xi;
    octet seed[lambda_bytes], tmp_seed[lambda_bytes];
    bigint s_hat[2], v_hat[2], t_hat[2], s[2], v[2], t[2], scw, vcw, tcw[2], convert[2], cw, tmp_t, tmp_v;
    if (!(k_in >> tmp_t))
        throw std::runtime_error("Missing initial DCF seed");
    bytesFromBigint(&seed[0], tmp_t, lambda_bytes);
    tmp_t = b;
    tmp_v = 0;
    for(int i = 0; i < n; i++){
        xi = x.get_bit(n - i - 1);
        if (!(k_in >> scw >> vcw >> tcw[0] >> tcw[1]))
            throw std::runtime_error("Incomplete DCF correction word");
        prng.SetSeed(seed);
        for(int j = 0; j < 2; j++){
            prng.get(t_hat[j], 1);
            prng.get(v_hat[j], n);
            prng.get(s_hat[j] ,n);
            s[j] = s_hat[j] ^ (tmp_t * scw);
            t[j] = t_hat[j] ^ (tmp_t * tcw[j]);
        }
        bytesFromBigint(&tmp_seed[0], v_hat[0], lambda_bytes);
        prng.SetSeed(tmp_seed);
        prng.get(convert[0], n);
        bytesFromBigint(&tmp_seed[0], v_hat[1], lambda_bytes);
        prng.SetSeed(tmp_seed);
        prng.get(convert[1], n);
        tmp_v = tmp_v + b * (-1) * (convert[xi] + tmp_t * vcw) + (1^b) * (convert[xi] + tmp_t * vcw);
        bytesFromBigint(&seed[0], s[xi], lambda_bytes);
        tmp_t = t[xi];
    }
    if (!(k_in >> cw))
        throw std::runtime_error("Missing final DCF correction");
    k_in.close();
    prng.SetSeed(seed);
    prng.get(convert[0], n);
    tmp_v = tmp_v + b * (-1) * (convert[0] + tmp_t * cw) + (1^b) * (convert[0] + tmp_t * cw);

    total_duration += std::chrono::duration<double>(
        std::chrono::high_resolution_clock::now() - start);
    return tmp_v;
}

// Garnet converts a signed bigint modulo 2^bits, even when the intermediate
// value has more limbs than the destination. Use this in every comparison.
inline Z2<bits> comparison_share(Z2<bits> opened, int party)
{
    const Z2<bits> u(evaluate(opened, party));
    opened += Z2<bits>(1) << (bits - 1);
    const Z2<bits> v(evaluate(opened, party));
    const Z2<bits> correction(opened.get_bit(bits - 1) ? 0 : party);
    return correction - (v - u);
}

// Only the offline test utility reads both parties' files.
inline void check_test_material()
{
    validate(0);
    validate(1);
    const Z2<bits> mask = mask_share(0) + mask_share(1);
    for (int x = 0; x < 4; ++x) {
        for (int y = 0; y < 4; ++y) {
            const auto opened = mask + Z2<bits>(y) - Z2<bits>(x);
            const auto result = comparison_share(opened, 0) + comparison_share(opened, 1);
            if (!(result == Z2<bits>(x > y ? 1 : 0)))
                throw std::runtime_error("DCF test failed. Generate a matching set of files.");
        }
    }
}

} // namespace oheap_dcf
