#include <stdlib.h>
#include "IntGroup.h"

using namespace std;

IntGroup::IntGroup(int size) {
  this->size = size;
  subp = (Int *)malloc(size * sizeof(Int));
}

IntGroup::~IntGroup() {
  free(subp);
}

void IntGroup::Set(Int *pts) {
  ints = pts;
}

// Compute modular inversion of the whole group.
//
// Uses Montgomery's batch-inversion trick: multiply everything into one
// running product, invert that once, then walk back extracting each
// individual inverse. That trick silently breaks if ANY ints[i] is zero --
// zero annihilates the running product, so the single ModInv() at the end
// can only ever yield 0, and that 0 then propagates through the walk-back
// multiplication and overwrites every other entry too, not just ints[i]
// itself. In this codebase a zero shows up whenever two points being added
// share the same x-coordinate (the elliptic-curve "blind point" case:
// P + P or P + (-P)), and Int::ModInv(0) deliberately returns 0 to flag
// that. Without this fix, one such coincidence corrupts the inverse of
// every other point in the same batch, not only the colliding one.
//
// Fix: invert each maximal run of nonzero entries independently, so a zero
// only blinds itself and never touches its neighbors. Callers still need to
// treat a zero entry as "no inverse" (it comes back as 0, matching
// Int::ModInv(0)), rather than trusting it as a valid inverse.
void IntGroup::ModInv() {

  int i = 0;
  while (i < size) {

    if (ints[i].IsZero()) {
      // Leave as 0; caller must special-case this index rather than use it.
      i++;
      continue;
    }

    int start = i;
    subp[start].Set(&ints[start]);
    i++;
    while (i < size && !ints[i].IsZero()) {
      subp[i].ModMulK1(&subp[i - 1], &ints[i]);
      i++;
    }
    int last = i - 1;

    Int inverse;
    inverse.Set(&subp[last]);
    inverse.ModInv();

    for (int k = last; k > start; k--) {
      Int newValue;
      newValue.ModMulK1(&subp[k - 1], &inverse);
      inverse.ModMulK1(&ints[k]);
      ints[k].Set(&newValue);
    }
    ints[start].Set(&inverse);
  }

}