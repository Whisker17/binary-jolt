-- =======================================================================================
--   This Sail RISC-V architecture model, comprising all files and
--   directories except where otherwise noted is subject the BSD
--   two-clause license in the LICENSE file.
--
--   SPDX-License-Identifier: BSD-2-Clause
-- =======================================================================================

import Sail.Sail
import LeanRV64D.Defs

open Sail
open ConcurrencyInterfaceV1
open LeanRV64D

def print_bits (_ : String) (_ : BitVec n) : Unit := ()
def print_string (_ : String) (_ : String) : Unit := ()
def prerr_string (_: String) : Unit := ()
def putchar {T} (_: T ) : Unit := ()
def string_of_int (z : Int) := s!"{z}"

section defs

variable [Arch]

-- Platform definitions
section Effectful

variable {Register : Type} {RegisterType : Register → Type} [DecidableEq Register] [Hashable Register]

-- The HTIF console: this platform has no console, so writes are discarded
-- and reads return the empty string.
def plat_term_write {α} (_ : α) : SailM Unit := pure ()
def plat_term_read (_ : Unit) : SailM String := pure ""

-- Reservations are model registers (model/sys/sys_reservation.sail).

-- This platform enables no experimental extensions.
def sys_enable_experimental_extensions (_ : Unit) : Bool := false

end Effectful

-- Termination of currentlyEnabled
instance : SizeOf extension where
  sizeOf := extension.ctorIdx

macro_rules | `(tactic| decreasing_trivial) => `(tactic| decide)
