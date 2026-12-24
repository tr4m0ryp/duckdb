//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/common/operator/constant_divisor.hpp
//
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/common/assert.hpp"
#include "duckdb/common/bit_utils.hpp"
#include "duckdb/common/operator/numeric_binary_operators.hpp"

#include <type_traits>

namespace duckdb {

#if defined(__SIZEOF_INT128__)

//! Divides 64-bit integers by a divisor that is only known at runtime but is the same for many rows, without a
//! hardware division per row (Granlund and Montgomery, Division by Invariant Integers using Multiplication, 1994).
//! With $\ell = \lceil \log_2 d \rceil$ and the magic number $m = \lfloor 2^{64} (2^\ell - d) / d \rfloor + 1$ the
//! quotient is exact for every 64-bit $n$ and every $d \geq 2$:
//! $$t = \lfloor m n / 2^{64} \rfloor, \quad \lfloor n / d \rfloor = \lfloor (t + \lfloor (n - t) / 2 \rfloor) /
//! 2^{\ell - 1} \rfloor$$
class ConstantDivisor {
public:
	using uint128 = unsigned __int128;

	template <class T>
	static bool CanUse(T divisor) {
		// zero needs an error or NULL, and the minimum value divided by -1 overflows
		return Magnitude(divisor) >= 2;
	}

	template <class T>
	explicit ConstantDivisor(T divisor_p)
	    : divisor(static_cast<uint64_t>(divisor_p)), magnitude(Magnitude(divisor_p)), sign(SignMask(divisor_p)) {
		D_ASSERT(magnitude >= 2);
		const auto log2_ceil = 64 - CountZeros<uint64_t>::Leading(magnitude - 1);
		const uint64_t power = log2_ceil == 64 ? 0 : uint64_t(1) << log2_ceil;
		magic = static_cast<uint64_t>((static_cast<uint128>(power - magnitude) << 64) / magnitude) + 1;
		shift = static_cast<uint8_t>(log2_ceil - 1);
	}

	//! Truncates towards zero, like the division operator
	template <class T>
	inline T Divide(T input) const {
		return static_cast<T>(Quotient(input));
	}

	//! The remainder has the sign of the input, like the modulo operator
	template <class T>
	inline T Modulo(T input) const {
		return static_cast<T>(static_cast<uint64_t>(input) - Quotient(input) * divisor);
	}

private:
	//! All bits set for a negative value, otherwise zero
	template <class T>
	static inline uint64_t SignMask(T value) {
		if constexpr (std::is_signed<T>::value) {
			return static_cast<uint64_t>(static_cast<int64_t>(value) >> 63);
		} else {
			return 0;
		}
	}

	template <class T>
	static inline uint64_t Magnitude(T value) {
		const auto mask = SignMask(value);
		return (static_cast<uint64_t>(value) ^ mask) - mask;
	}

	template <class T>
	inline uint64_t Quotient(T input) const {
		const auto input_magnitude = Magnitude(input);
		const auto high = static_cast<uint64_t>((static_cast<uint128>(magic) * input_magnitude) >> 64);
		const auto quotient = (high + ((input_magnitude - high) >> 1)) >> shift;
		if constexpr (std::is_signed<T>::value) {
			const auto mask = SignMask(input) ^ sign;
			return (quotient ^ mask) - mask;
		} else {
			return quotient;
		}
	}

private:
	uint64_t divisor;
	uint64_t magnitude;
	uint64_t sign;
	uint64_t magic;
	uint8_t shift;
};

template <class T, class OP>
struct SupportsConstantDivisor {
	static constexpr bool VALUE =
	    (std::is_same<OP, DivideOperator>::value || std::is_same<OP, ModuloOperator>::value) &&
	    (std::is_same<T, int32_t>::value || std::is_same<T, int64_t>::value || std::is_same<T, uint32_t>::value ||
	     std::is_same<T, uint64_t>::value);
};

#else

template <class T, class OP>
struct SupportsConstantDivisor {
	static constexpr bool VALUE = false;
};

#endif

} // namespace duckdb
