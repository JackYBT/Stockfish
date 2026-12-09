/*
  Stockfish, a UCI chess playing engine derived from Glaurung 2.1
  Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)

  Stockfish is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Stockfish is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#include "movepick.h"

#include <cassert>
#include <limits>

#if defined(USE_AVX2)
    #include <immintrin.h>
#endif

#include "bitboard.h"
#include "misc.h"
#include "position.h"

namespace Stockfish {

enum Stages : i8 {
    TT,
    INIT_FIRST_STAGE,

    GOOD_CAPTURE,
    GOOD_QUIET,
    BAD_MOVES,

    QSEARCH,

    EVASION,

    PROBCUT,
};

namespace {

#ifdef USE_AVX512
// Sorts up to 16 moves.
struct MoveSorter {
    static constexpr int MAX_ELEMENTS = 16;

    // Set the uninitialized move values to INT_MIN, so that they sort less than any other move
    __m512i sortedValues = _mm512_set1_epi32(std::numeric_limits<int>::min());
    __m512i sortedMoves  = _mm512_setzero_si512();

    void insert(const ExtMove& m) {
        const __m512i move  = _mm512_set1_epi32(m.raw());
        const __m512i value = _mm512_set1_epi32(m.value);

        assert(m.value > std::numeric_limits<int>::min());
        const u16 below = _mm512_cmplt_epi32_mask(sortedValues, value);

        // min picks the new score at the insertion point and the previous lane's score after it.
        const __m512i predecessors = _mm512_alignr_epi32(sortedValues, value, 15);
        sortedValues = _mm512_mask_min_epi32(sortedValues, below, value, predecessors);
        sortedMoves  = _mm512_mask_expand_epi32(move, _kadd_mask16(below, -1), sortedMoves);
    }

    void write_sorted(ExtMove* moves, isize count) const {
        static_assert(sizeof(ExtMove) == 8);
        assert(count <= MAX_ELEMENTS);

        // Because values and moves are stored separately, we need to reassemble the ExtMoves
        auto write = [&](int offset, const __m512i indices) {
            const isize storeCount = count - offset;

            if (storeCount > 0)
            {
                const __m512i extMoves =
                  _mm512_permutex2var_epi32(sortedMoves, indices, sortedValues);
                _mm512_mask_storeu_epi64(moves + offset, (1 << storeCount) - 1, extMoves);
            }
        };

        write(0, _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23));
        write(8, _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31));
    }
};
#elif defined(USE_AVX2)
// Sorts up to 16 moves.
struct MoveSorter {
    static constexpr int MAX_ELEMENTS = 16;

    // Set the uninitialized move values to INT_MIN, so that they sort less than any other move
    __m256i sortedValues0 = _mm256_set1_epi32(std::numeric_limits<int>::min());
    __m256i sortedValues1 = _mm256_set1_epi32(std::numeric_limits<int>::min());
    __m256i sortedMoves0  = _mm256_setzero_si256();
    __m256i sortedMoves1  = _mm256_setzero_si256();

    void insert(const ExtMove& m) {
        assert(m.value > std::numeric_limits<int>::min());

        const __m256i value = _mm256_set1_epi32(m.value);
        const __m256i move  = _mm256_set1_epi32(m.raw());
        const __m256i shift = _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6);

        // Update high half [8..15] first while old [0..7] is still intact (minimizes live YMM regs).
        const __m256i below1   = _mm256_cmpgt_epi32(value, sortedValues1);
        const __m256i predVal1 = _mm256_alignr_epi8(
          sortedValues1, _mm256_permute2x128_si256(sortedValues0, sortedValues1, 0x21), 12);
        const __m256i predMov1 = _mm256_alignr_epi8(
          sortedMoves1, _mm256_permute2x128_si256(sortedMoves0, sortedMoves1, 0x21), 12);
        const __m256i belowPrev1 = _mm256_cmpgt_epi32(value, predVal1);

        sortedValues1 =
          _mm256_blendv_epi8(sortedValues1, _mm256_min_epi32(value, predVal1), below1);
        sortedMoves1 =
          _mm256_blendv_epi8(_mm256_blendv_epi8(sortedMoves1, move, below1), predMov1, belowPrev1);

        // Now update low half [0..7].
        const __m256i below0 = _mm256_cmpgt_epi32(value, sortedValues0);
        const __m256i predVal0 =
          _mm256_blend_epi32(_mm256_permutevar8x32_epi32(sortedValues0, shift), value, 0x01);
        const __m256i predMov0   = _mm256_permutevar8x32_epi32(sortedMoves0, shift);
        const __m256i belowPrev0 = _mm256_cmpgt_epi32(value, predVal0);

        sortedValues0 =
          _mm256_blendv_epi8(sortedValues0, _mm256_min_epi32(value, predVal0), below0);
        sortedMoves0 =
          _mm256_blendv_epi8(_mm256_blendv_epi8(sortedMoves0, move, below0), predMov0, belowPrev0);
    }

    static void store_partial4(ExtMove* dst, __m256i v, isize n) {
        if (n >= 4)
        {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), v);
            return;
        }
        __m128i lo = _mm256_castsi256_si128(v);
        if (n >= 2)
        {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), lo);
            dst += 2;
            lo = _mm256_extracti128_si256(v, 1);
            n -= 2;
        }
        if (n >= 1)
            _mm_storel_epi64(reinterpret_cast<__m128i*>(dst), lo);
    }

    static void write_chunk8(ExtMove* dst, __m256i movesVec, __m256i valuesVec, isize n) {
        if (n <= 0)
            return;
        const __m256i lo   = _mm256_unpacklo_epi32(movesVec, valuesVec);
        const __m256i hi   = _mm256_unpackhi_epi32(movesVec, valuesVec);
        const __m256i out0 = _mm256_permute2x128_si256(lo, hi, 0x20);
        store_partial4(dst, out0, n);
        if (n > 4)
        {
            const __m256i out1 = _mm256_permute2x128_si256(lo, hi, 0x31);
            store_partial4(dst + 4, out1, n - 4);
        }
    }

    void write_sorted(ExtMove* moves, isize count) const {
        static_assert(sizeof(ExtMove) == 8);
        assert(count <= MAX_ELEMENTS);

        write_chunk8(moves, sortedMoves0, sortedValues0, count);
        if (count > 8)
            write_chunk8(moves + 8, sortedMoves1, sortedValues1, count - 8);
    }
};
#endif


// Sort moves in descending order up to and including a given limit.
// The order of moves smaller than the limit is left unspecified.
// Keep out-of-line on AVX2 so MovePicker::next_move() does not incur 32-byte
// stack realignment or YMM spills/vzeroupper on the TT/select fast paths.
#if defined(USE_AVX2) && !defined(USE_AVX512) && (defined(__GNUC__) || defined(__clang__))
__attribute__((noinline))
#endif
void partial_insertion_sort(ExtMove* begin, ExtMove* end, int limit) {

    if (end - begin <= 1)
        return;

    ExtMove *sortedEnd = begin, *p = begin;

#if defined(USE_AVX512) || defined(USE_AVX2)
    MoveSorter sorter;
    for (; p < end; ++p)
        if (p->value >= limit)
        {
            if (sortedEnd - begin >= MoveSorter::MAX_ELEMENTS
                || p->value == std::numeric_limits<int>::min())  // sorter full or INT_MIN sentinel
                break;

            sorter.insert(*p);
            *p = *sortedEnd++;
        }
    sorter.write_sorted(begin, sortedEnd - begin);
    // Use scalar implementation for any remaining elements
#endif

    for (; p < end; ++p)
        if (p->value >= limit)
        {
            ExtMove tmp = *p, *q;
            *p          = *sortedEnd;
            for (q = sortedEnd++; q != begin && *(q - 1) < tmp; --q)
                *q = *(q - 1);
            *q = tmp;
        }
}

}  // namespace


// Constructors of the MovePicker class. As arguments, we pass information
// to decide which class of moves to emit, to help sorting the (presumably)
// good moves first, and how important move ordering is at the current node.

// MovePicker constructor for the main search and for the quiescence search
MovePicker::MovePicker(const Position&              p,
                       Move                         ttm,
                       Depth                        d,
                       const ButterflyHistory*      mh,
                       const LowPlyHistory*         lph,
                       const CapturePieceToHistory* cph,
                       const PieceToHistory**       ch,
                       const SharedHistories*       sh,
                       int                          pl) :
    pos(p),
    mainHistory(mh),
    lowPlyHistory(lph),
    captureHistory(cph),
    continuationHistory(ch),
    sharedHistory(sh),
    ttMove(ttm),
    depth(d),
    ply(pl) {

    first_stage = pos.checkers() ? EVASION : depth > 0 ? GOOD_CAPTURE : QSEARCH;

    stage = ttm && pos.legal(ttm) ? TT : INIT_FIRST_STAGE;
}

// MovePicker constructor for ProbCut: we generate captures with Static Exchange
// Evaluation (SEE) greater than or equal to the given threshold.
MovePicker::MovePicker(const Position& p, Move ttm, int th, const CapturePieceToHistory* cph) :
    pos(p),
    captureHistory(cph),
    ttMove(ttm),
    threshold(th) {

    assert(!pos.checkers());

    first_stage = PROBCUT;
    stage       = ttm && pos.capture_stage(ttm) && pos.legal(ttm) ? TT : INIT_FIRST_STAGE;
}

// Assigns a numerical value to each move in a list, used for sorting.
// Captures are ordered by Most Valuable Victim (MVV), preferring captures
// with a good history. Quiet moves are ordered using the history tables.
template<GenType Type>
ExtMove* MovePicker::generate_and_score() {

    static_assert(Type == CAPTURES || Type == QUIETS || Type == EVASIONS, "Wrong type");

    const Color us = pos.side_to_move();

    [[maybe_unused]] Bitboard threatByLesser[KING + 1];
    if constexpr (Type == QUIETS)
    {
        threatByLesser[PAWN]   = 0;
        threatByLesser[KNIGHT] = threatByLesser[BISHOP] = pos.threats_by(PAWN);
        threatByLesser[ROOK] =
          pos.threats_by(KNIGHT) | pos.threats_by(BISHOP) | threatByLesser[KNIGHT];
        threatByLesser[QUEEN] = pos.threats_by(ROOK) | threatByLesser[ROOK];
        threatByLesser[KING]  = 0;
    }

    const MoveList<Type> ml(pos);  // move generation

    [[maybe_unused]] const Bitboard threats =
      Type == CAPTURES && ml.size() ? pos.threats_by(ALL_PIECES) : 0;

    const auto* mainHist = Type != CAPTURES ? &(*mainHistory)[us] : nullptr;
    const auto* pawnHist = Type == QUIETS ? &sharedHistory->pawn_entry(pos) : nullptr;
    const auto* ch0      = Type != CAPTURES ? continuationHistory[0] : nullptr;
    const auto* ch1      = Type == QUIETS ? continuationHistory[1] : nullptr;
    const auto* ch2      = Type == QUIETS ? continuationHistory[2] : nullptr;
    const auto* ch3      = Type == QUIETS ? continuationHistory[3] : nullptr;
    const auto* ch5      = Type == QUIETS ? continuationHistory[5] : nullptr;
    const auto* lph =
      Type == QUIETS && ply < LOW_PLY_HISTORY_SIZE ? &(*lowPlyHistory)[ply] : nullptr;

    ExtMove* it = cur;
    for (const Move move : ml)
    {
        ExtMove& m = *it++;
        m          = move;

        const Square    from          = m.from_sq();
        const Square    to            = m.to_sq();
        const Piece     pc            = pos.moved_piece(m);
        const PieceType pt            = type_of(pc);
        const Piece     capturedPiece = pos.piece_on(to);

        if constexpr (Type == CAPTURES)
            m.value =
              capture_entry(*captureHistory, pos, move, threats) + 7 * PieceValue[capturedPiece];

        else if constexpr (Type == QUIETS)
        {
            // Use a local accumulator to eliminate redundant stores to m.value

            // histories
            int value = 2 * (*mainHist)[m.raw()];
            value += 2 * (*pawnHist)[pc][to];
            value += (*ch0)[pc][to];
            value += (*ch1)[pc][to];
            value += (*ch2)[pc][to];
            value += (*ch3)[pc][to];
            value += (*ch5)[pc][to];

            // penalty for moving to a square threatened by a lesser piece
            // or bonus for escaping an attack by a lesser piece.
            int v = 20 * (bool(threatByLesser[pt] & from) - bool(threatByLesser[pt] & to));
            value += PieceValue[pt] * v;

            if (lph)
                value += 8 * (*lph)[m.raw()] / (1 + ply);

            // bonus for checks
            if ((pos.check_squares(pt) & to) && pos.see_ge(m, -75))
                value += 16384;

            m.value = value;
        }

        else  // Type == EVASIONS
        {
            if (pos.capture_stage(m))
                m.value = PieceValue[capturedPiece] + (1 << 28);
            else
                m.value = (*mainHist)[m.raw()] + (*ch0)[pc][to];
        }
    }
    return it;
}

// Returns the next move satisfying a predicate function.
// This never returns the TT move, as it was emitted before.
template<typename Pred>
Move MovePicker::select(Pred filter) {

    for (; cur < endCur; ++cur)
        if (*cur != ttMove && filter())
            return *cur++;

    return Move::none();
}

// This is the most important method of the MovePicker class. We emit one
// new legal move on every call until there are no more moves left,
// picking the move with the highest score from a list of generated moves.
Move MovePicker::next_move() {

    constexpr int goodQuietThreshold = -14000;
dispatch:
    switch (stage)
    {

    case TT :
        stage = INIT_FIRST_STAGE;
        return ttMove;

    case INIT_FIRST_STAGE :
        cur = endBadMoves = moves;

        if (first_stage == EVASION)
            endCur = generate_and_score<EVASIONS>();
        else
            endCur = generate_and_score<CAPTURES>();

        partial_insertion_sort(cur, endCur, std::numeric_limits<int>::min());

        stage = first_stage;
        goto dispatch;

    case GOOD_CAPTURE :
        if (Move move = select([&]() {
                if (pos.see_ge(*cur, -cur->value / 18))
                    return true;
                *endBadMoves++ = *cur;
                return false;
            }))
            return move;

        endBadCaptures = endBadMoves;

        if (!skipQuiets)
        {
            // initialize quiet moves
            cur    = endBadMoves;
            endCur = generate_and_score<QUIETS>();

            partial_insertion_sort(cur, endCur, -3560 * depth);

            stage = GOOD_QUIET;
            [[fallthrough]];

        case GOOD_QUIET :
            if (Move move = select([&]() {
                    if (cur->value > goodQuietThreshold)
                        return true;
                    *endBadMoves++ = *cur;
                    return false;
                }))
                return move;
        }

        // Prepare the pointers to loop over the bad captures
        cur    = moves;
        endCur = endBadMoves;

        stage = BAD_MOVES;
        [[fallthrough]];

    case BAD_MOVES :
    case QSEARCH :
    case EVASION :
        return select([]() { return true; });

    case PROBCUT :
        return select([&]() { return pos.see_ge(*cur, threshold); });

    default :
        assert(false);
        sf_unreachable();
    }
}

void MovePicker::skip_quiet_moves() {
    skipQuiets = true;
    if (stage == BAD_MOVES || stage == GOOD_QUIET)
        endCur = endBadMoves = endBadCaptures;  // discards current-stage and bad quiet moves
}

}  // namespace Stockfish
