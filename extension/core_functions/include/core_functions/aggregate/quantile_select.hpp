//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/core_functions/aggregate/quantile_select.hpp
//
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/common/helper.hpp"
#include "duckdb/common/limits.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>

namespace duckdb {

//! Selection for quantiles over plain numbers: partitions values[begin, end) around the value of rank nth, with the
//! same postcondition as std::nth_element. Partitioning does not branch on the values, which a quantile of unsorted
//! data mispredicts half of the time, and the pivots come from a sample as in Floyd and Rivest (Algorithm 489, 1975),
//! so that a median reads each value about twice.
template <class T, bool DESC>
struct QuantileSelect {
	//! Below this size std::nth_element is as fast
	static constexpr idx_t SMALL_SIZE = 64;
	//! Above this size the pivot is selected from a sample
	static constexpr idx_t SAMPLE_SIZE = 600;

	static inline bool Less(const T &left, const T &right) {
		return DESC ? right < left : left < right;
	}

	static void Select(T *values, idx_t begin, idx_t nth, idx_t end) {
		// the number of values that may be visited before giving up on the pivots
		auto budget = 8 * (end - begin);
		while (end - begin > SMALL_SIZE) {
			const auto count = end - begin;
			if (budget < count) {
				break;
			}
			budget -= count;
			const T pivot = count > SAMPLE_SIZE
			                    ? SamplePivot(values, begin, nth, end)
			                    : MedianOfThree(values[begin], values[begin + count / 2], values[end - 1]);
			// [begin, lower) < pivot
			const auto lower = Partition(values, begin, end, [&](const T &value) { return Less(value, pivot); });
			if (nth < lower) {
				end = lower;
				continue;
			}
			// [lower, upper) = pivot
			const auto upper = Partition(values, lower, end, [&](const T &value) { return !Less(pivot, value); });
			if (nth < upper) {
				return;
			}
			begin = upper;
		}
		std::nth_element(values + begin, values + nth, values + end, Less);
	}

	//! Moves the smallest value of [begin, end) to the front
	static void SelectFirst(T *values, idx_t begin, idx_t end) {
		T smallest = values[begin];
		for (idx_t i = begin + 1; i < end; i++) {
			smallest = Less(values[i], smallest) ? values[i] : smallest;
		}
		auto position = begin;
		while (values[position] != smallest) {
			position++;
		}
		std::swap(values[begin], values[position]);
	}

private:
	template <class PREDICATE>
	static inline idx_t Partition(T *values, idx_t begin, idx_t end, PREDICATE &&predicate) {
		auto boundary = begin;
		for (idx_t i = begin; i < end; i++) {
			const T value = values[i];
			const bool in_front = predicate(value);
			values[i] = values[boundary];
			values[boundary] = value;
			boundary += in_front;
		}
		return boundary;
	}

	static inline T MedianOfThree(const T &a, const T &b, const T &c) {
		const T low = Less(b, a) ? b : a;
		const T high = Less(b, a) ? a : b;
		const T capped = Less(c, high) ? c : high;
		return Less(capped, low) ? low : capped;
	}

	//! Selects a value close to rank nth, on the side that lets the next partition discard the most
	static T SamplePivot(T *values, idx_t begin, idx_t nth, idx_t end) {
		const auto n = static_cast<double>(end - begin);
		const auto rank = static_cast<double>(nth - begin);
		// $$s = \frac{1}{2} n^{2/3}, \quad \sigma = \frac{1}{2} \sqrt{\ln(n) \, s \, (n - s) / n}$$
		const auto log_n = std::log(n);
		const auto sample = 0.5 * std::exp(2.0 * log_n / 3.0);
		auto deviation = 0.5 * std::sqrt(log_n * sample * (n - sample) / n);
		if (rank < n / 2) {
			deviation = -deviation;
		}
		// the sample is stored around nth, positioned so that nth is its (shifted) rank
		const auto before = std::max(0.0, std::min(rank, rank * sample / n - deviation));
		const auto after = std::max(0.0, std::min(n - 1 - rank, (n - rank) * sample / n + deviation));
		const auto sample_begin = nth - static_cast<idx_t>(before);
		const auto sample_end = nth + static_cast<idx_t>(after) + 1;
		// spread the sample over the input, whose order can be correlated with the values
		const auto sample_count = sample_end - sample_begin;
		const auto stride = (end - begin) / sample_count;
		for (idx_t i = 0; i < sample_count; i++) {
			std::swap(values[sample_begin + i], values[begin + i * stride]);
		}
		Select(values, sample_begin, nth, sample_end);
		return values[nth];
	}
};

//! Whether values that compare equal are also identical and NaN does not occur, which makes every selection algorithm
//! return the same value. Negative zero and NaN are the only exceptions.
template <class T>
inline bool QuantileValuesAreDistinguishable(const T *values, idx_t count) {
	if constexpr (std::is_floating_point<T>::value) {
		using BITS = typename std::conditional<sizeof(T) == sizeof(int64_t), int64_t, int32_t>::type;
		BITS exceptions = 0;
		for (idx_t i = 0; i < count; i++) {
			BITS bits;
			memcpy(&bits, values + i, sizeof(T));
			exceptions |=
			    static_cast<BITS>(values[i] != values[i]) | static_cast<BITS>(bits == NumericLimits<BITS>::Minimum());
		}
		return exceptions == 0;
	} else {
		return true;
	}
}

//! Partitions [begin, end) around rank nth and, if next is nth + 1, also moves the value of that rank in place.
//! Returns false without changing the values if they need a comparator.
template <class T>
inline bool TryQuantileSelect(T *values, idx_t begin, idx_t nth, idx_t next, idx_t end, bool desc) {
	if (end - begin <= QuantileSelect<T, false>::SMALL_SIZE ||
	    !QuantileValuesAreDistinguishable(values + begin, end - begin)) {
		return false;
	}
	if (desc) {
		QuantileSelect<T, true>::Select(values, begin, nth, end);
		if (next != nth) {
			QuantileSelect<T, true>::SelectFirst(values, next, end);
		}
	} else {
		QuantileSelect<T, false>::Select(values, begin, nth, end);
		if (next != nth) {
			QuantileSelect<T, false>::SelectFirst(values, next, end);
		}
	}
	return true;
}

} // namespace duckdb
