/-!
# Proposition 2 (Sequence consistency), Section 3.4 of the paper

Core Lean 4 only (no Mathlib).  Run:  `lean SequenceConsistency.lean`

Tokens are `Nat`, prefixes are `List Nat` (prompt tokens followed by the
generated tokens).  Every hypothesis the proof uses is an explicit argument
of `sequence_consistency`; the `example`s at the end show that dropping any
one of them breaks the conclusion.
-/

/-- One execution environment under Eq. 3.  The GPU side takes the remaining
length budget `n` as an extra argument, so it may change from step to step:
the proof assumes nothing about the GPU beyond hypothesis `h₁`/`h₂`.
The reference sees only the prefix.  That is the formal content of schedule
invariance: its answer cannot depend on when it is called or on how the
prefix was split into chunks. -/
structure Env where
  gpu  : Nat → List Nat → Nat    -- GPU top-1 token at this step
  keep : Nat → List Nat → Bool   -- observed margin μ > τ
  ref  : List Nat → Nat          -- this host's reference: min argmax z̄ref

/-- Eq. 3: keep the GPU top-1 if μ > τ, otherwise the reference token. -/
def Env.commit (e : Env) (n : Nat) (p : List Nat) : Nat :=
  if e.keep n p then e.gpu n p else e.ref p

/-- Greedy loop with length budget `n` (the length limit) and a stop rule
checked on the extended prefix (EOS token, stop strings).  The stopping token
is emitted, then generation ends. -/
def gen (e : Env) (stop : List Nat → Bool) : Nat → List Nat → List Nat
  | 0, _ => []
  | n + 1, p =>
    if stop (p ++ [e.commit n p]) then [e.commit n p]
    else e.commit n p :: gen e stop n (p ++ [e.commit n p])

/-- `Reached e stop N x m q`: run from prompt `x` with budget `N`,
environment `e` makes a decision at prefix `q` with remaining budget `m`.
These are the "steps of a common prefix" the paper quantifies over. -/
inductive Reached (e : Env) (stop : List Nat → Bool) :
    Nat → List Nat → Nat → List Nat → Prop
  | here {n p} : Reached e stop (n + 1) p n p
  | next {n p m q} :
      stop (p ++ [e.commit n p]) = false →
      Reached e stop n (p ++ [e.commit n p]) m q →
      Reached e stop (n + 1) p m q

/-- One step.  The paper's three cases are the four `keep` combinations
(the mixed case twice).  Every one of them uses `hr`: when Prop. 1's Δ is
measured against each host's own reference, even "both keep" needs the two
references to agree. -/
theorem step_agree (e₁ e₂ : Env) (n : Nat) (p : List Nat)
    (h₁ : e₁.keep n p = true → e₁.gpu n p = e₁.ref p)
    (h₂ : e₂.keep n p = true → e₂.gpu n p = e₂.ref p)
    (hr : e₁.ref p = e₂.ref p) :
    e₁.commit n p = e₂.commit n p := by
  unfold Env.commit
  cases k₁ : e₁.keep n p <;> cases k₂ : e₂.keep n p
  · simpa using hr                                   -- both escalate
  · simp; rw [h₂ k₂]; exact hr                       -- 1 escalates, 2 keeps
  · simp; rw [h₁ k₁]; exact hr                       -- 1 keeps, 2 escalates
  · simp; rw [h₁ k₁, h₂ k₂]; exact hr                -- both keep

/-- Proposition 2.  Hypotheses:
* one prompt `x` for both environments (same prompt token ids);
* one stop rule `stop` and one length budget `N` for both;
* `h₁`, `h₂`: at every reached prefix, keeping implies GPU top-1 = that
  host's reference token (what Prop. 1's condition delivers, see
  `check_z3.py` P1.3);
* `hr`: the two hosts' references return the same token on every reached
  prefix (argmax stability; schedule invariance is built into `Env.ref`). -/
theorem sequence_consistency (e₁ e₂ : Env) (stop : List Nat → Bool)
    (N : Nat) (x : List Nat)
    (h₁ : ∀ m q, Reached e₁ stop N x m q →
      e₁.keep m q = true → e₁.gpu m q = e₁.ref q)
    (h₂ : ∀ m q, Reached e₂ stop N x m q →
      e₂.keep m q = true → e₂.gpu m q = e₂.ref q)
    (hr : ∀ m q, Reached e₁ stop N x m q → e₁.ref q = e₂.ref q) :
    gen e₁ stop N x = gen e₂ stop N x := by
  induction N generalizing x with
  | zero => rfl
  | succ n ih =>
    have key : e₁.commit n x = e₂.commit n x :=
      step_agree e₁ e₂ n x (h₁ n x .here) (h₂ n x .here) (hr n x .here)
    simp only [gen]
    rw [key]
    cases hs : stop (x ++ [e₂.commit n x])
    · have hs₁ : stop (x ++ [e₁.commit n x]) = false := key ▸ hs
      simp only [Bool.false_eq_true, ite_false]
      congr 1
      rw [← key]
      apply ih
      · exact fun m q hq => h₁ m q (.next hs₁ hq)
      · intro m q hq
        rw [key] at hq
        exact h₂ m q (.next hs hq)
      · exact fun m q hq => hr m q (.next hs₁ hq)
    · simp

/-! ## Each hypothesis is needed

Concrete environments; `decide` evaluates both runs. -/

/-- Keeps or escalates everywhere, with fixed GPU and reference tokens. -/
def const (k : Bool) (g r : Nat) : Env := ⟨fun _ _ => g, fun _ _ => k, fun _ => r⟩

def never : List Nat → Bool := fun _ => false
def eosZero : List Nat → Bool := fun q => q.getLast? == some 0

-- Same decisions, different stop rule (e.g. a different EOS id or stop string).
example : gen (const false 0 0) eosZero 3 [] ≠ gen (const false 0 0) never 3 [] := by
  decide

-- Same decisions, different length budget (max_tokens / max_model_len).
example : gen (const false 0 0) never 2 [] ≠ gen (const false 0 0) never 3 [] := by
  decide

-- Different prompts.
example : gen ⟨fun _ _ => 0, fun _ _ => false, fun p => p.headD 0⟩ never 1 [5] ≠
          gen ⟨fun _ _ => 0, fun _ _ => false, fun p => p.headD 0⟩ never 1 [6] := by
  decide

-- `hr` dropped: both environments keep and satisfy h₁, h₂ (GPU = own
-- reference), but the two references disagree.
example : gen (const true 0 0) never 1 [] ≠ gen (const true 1 1) never 1 [] := by
  decide

-- `h₁` dropped: environment 1 keeps a GPU token that is not the reference's.
example : gen (const true 1 0) never 1 [] ≠ gen (const false 1 0) never 1 [] := by
  decide

#print axioms step_agree
#print axioms sequence_consistency
