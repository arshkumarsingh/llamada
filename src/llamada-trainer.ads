with Llamada.Data;
with Llamada.GPU;
with Llamada.Model;
with Llamada.Training;

--  train.py's training loop (lines 263-301), an iteration at a time: the
--  gradient of the loss over Batch_Size * Gradient_Accumulation_Steps
--  windows, its micro-steps each adding loss / gradient_accumulation_steps,
--  clipped by norm, then an AdamW step at get_lr's rate; and its
--  evaluation (estimate_loss, lines 216-231).  llamada_train's "train"
--  calls them in that order; scripts/check.ps1, piece "training", checks
--  each against model.py and torch in float64.
generic
   with package T is new Llamada.Training (<>);
package Llamada.Trainer is

   use type T.E.Layer_Array_Ref;
   use type T.E.Vocab_Dim_Ref;

   --  train.py's settings for the loop, named and defaulted as it names
   --  and defaults them.  Like train.py, lr_decay_iters is Max_Iters and
   --  min_lr is 0; iterations run from 0 to Max_Iters.  Its evaluation's
   --  too: every Eval_Interval iterations, Eval_Iters batches of each
   --  split; Eval_Only and Always_Save_Checkpoint are llamada_train's to
   --  act on.  (train.py would divide by an eval_interval of 0, and take
   --  the mean of no losses with an eval_iters of 0.)
   type Settings is record
      Batch_Size                  : Positive := 128;
      Gradient_Accumulation_Steps : Positive := 4;
      Max_Iters                   : Natural := 100_000;
      Learning_Rate               : Long_Float := 5.0E-4;
      Weight_Decay                : Long_Float := 0.1;
      Beta1                       : Long_Float := 0.9;
      Beta2                       : Long_Float := 0.95;
      Grad_Clip                   : Long_Float := 1.0;  --  0: none
      Decay_LR                    : Boolean := True;
      Warmup_Iters                : Natural := 1000;
      Eval_Interval               : Positive := 2000;
      Eval_Iters                  : Positive := 100;
      Eval_Only                   : Boolean := False;
      Always_Save_Checkpoint      : Boolean := False;
   end record;

   --  Whether train.py would run with these: get_lr divides by
   --  lr_decay_iters - warmup_iters.
   function Valid (S : Settings) return Boolean is
     (S.Grad_Clip >= 0.0
      and then (not S.Decay_LR or else S.Max_Iters > S.Warmup_Iters));

   --  The windows one iteration reads.
   function Windows_Per_Iteration (S : Settings) return Positive is
     (S.Batch_Size * S.Gradient_Accumulation_Steps);

   --  Each task's own scratch: its activations, its backward pass's state
   --  and one window's gradient: in G, or with the GPU, in DG.
   type Task_Space is record
      A  : T.Activations;
      B  : T.Backward_State;
      G  : T.E.Weights;
      DG : aliased T.Device_Gradients;
   end record;
   type Task_Array is array (Positive range <>) of Task_Space;

   --  Room for Workers tasks, and with the GPU, the batch's gradient on
   --  the device, the windows' added into it in turn.
   type Workspace (Workers : Positive) is record
      Tasks  : Task_Array (1 .. Workers);
      On_GPU : Boolean := False;
      Sum    : T.Device_Gradients;
   end record;
   type Workspace_Ref is access Workspace;

   --  Room for Workers tasks, for a model shaped as W, on the CPU or with
   --  the GPU (open already).
   procedure Allocate
     (W       : T.E.Weights;
      Workers : Positive;
      Space   : out Workspace_Ref;
      On_GPU  : Boolean := False)
     with Pre => W.Layers /= null
                 and then (not On_GPU or else Llamada.GPU.Is_Open);

   type Loss_Array is array (Positive range <>) of Real;

   --  Task time spent on a batch's windows, summed over them: in their
   --  forward passes and losses, and in their backward passes (adding
   --  into G included, waiting for a window's turn not).
   type Times is record
      Forward  : Duration := 0.0;
      Backward : Duration := 0.0;
   end record;

   --  Set G to the gradient, with respect to W, of the sum of the windows'
   --  losses at Starts of Ids, each window's being the sum of its
   --  positions' cross-entropies over Count: model.py's mean over a batch,
   --  divided by gradient_accumulation_steps, when Count is all of their
   --  positions.  Each window is Seq_Len + 1 ids, x its first Seq_Len and
   --  y its last.  Up to Workers tasks at once, each with Space's room of
   --  its own; the windows' gradients are added in their order, so G is
   --  the same whatever Workers is.  Losses (K) is window K's mean loss.
   --  With On, the device's copy of W, the whole step runs on the GPU
   --  (Space allocated for it), with the same G.  Raises
   --  Data.Format_Error for a window that runs past the shard or an id
   --  the model's vocabulary lacks.
   procedure Batch_Gradient
     (W       : T.E.Weights;
      Ids     : Data.Id_Array;
      Starts  : Data.Offset_Array;
      Count   : Positive;
      Space   : in out Workspace;
      Workers : Positive;
      G       : T.E.Weights;
      Losses  : out Loss_Array;
      Spent   : out Times;
      On      : access constant T.Device_Weights := null)
     with Pre => Starts'Length > 0
                 and then Workers <= Space.Workers
                 and then (On = null) = (not Space.On_GPU)
                 and then Losses'First = Starts'First
                 and then Losses'Last = Starts'Last
                 and then W.Layers /= null
                 and then G.Layers /= null;

   --  train.py's estimate_loss for one split, its batches read again from
   --  the first: Mean is the mean of S.Eval_Iters batches' losses, each
   --  the mean of S.Batch_Size windows' (each window's as
   --  Evaluation.Window_Losses computes it), the windows the first
   --  S.Eval_Iters * S.Batch_Size at Starts of Ids, in order.  Each batch's
   --  loss is kept as a float, as train.py's losses tensor keeps it, and
   --  their mean is a float, as losses.mean () is.  Up to Workers tasks at
   --  once, each with its activations in Space; Mean is the same whatever
   --  Workers is, and with On, the device's copy of W, on the GPU (Space
   --  allocated for it), the same as Evaluation's there.  Raises
   --  Data.Format_Error as Batch_Gradient does.
   procedure Estimate_Loss
     (S       : Settings;
      W       : T.E.Weights;
      Ids     : Data.Id_Array;
      Starts  : Data.Offset_Array;
      Space   : in out Workspace;
      Workers : Positive;
      Mean    : out Real;
      On      : access constant T.Device_Weights := null)
     with Pre => Long_Long_Integer (Starts'Length)
                   >= Long_Long_Integer (S.Eval_Iters)
                      * Long_Long_Integer (S.Batch_Size)
                 and then Workers <= Space.Workers
                 and then (On = null) = (not Space.On_GPU)
                 and then W.Layers /= null;

   --  train.py's get_lr (Iter), or its learning_rate without decay_lr.
   function Learning_Rate (S : Settings; Iter : Natural) return Long_Float
     with Pre => Valid (S);

   --  clip_grad_norm_ (model.parameters (), grad_clip) when grad_clip is
   --  not 0: Norm is the norm before, Clipped whether G was scaled.  With
   --  grad_clip 0, G is left alone and Norm is 0.
   procedure Clip
     (S       : Settings;
      G       : T.E.Weights;
      Norm    : out Long_Float;
      Clipped : out Boolean)
     with Pre => Valid (S) and then G.Layers /= null;

   --  optimizer.step () at rate LR with S's AdamW settings.
   procedure Step
     (S      : Settings;
      W      : T.E.Weights;
      G      : T.E.Weights;
      State  : in out T.Optimizer_State;
      LR     : Long_Float)
     with Pre => W.Layers /= null and then G.Layers /= null
                 and then State.M.Layers /= null;

   --  llamada_train's -save, train.py's checkpoint: into Dir (made if it
   --  isn't there), model.bin, W as a checkpoint in run.c's format
   --  (train.py's model_export, version 0), and ckpt.bin, llamada's
   --  checkpoint of the run (Model.Saved_Magic): State.Step, the
   --  iterations done, Best, train.py's best_val_loss, then W and AdamW's
   --  moments.  Rope: the RoPE tables W's checkpoint carried.  Each file
   --  is written under its name with ".tmp" added, then put in place of
   --  the last one: a run stopped while writing leaves that one whole, and
   --  one stopped between deleting it and the rename leaves the new one,
   --  whole, under the ".tmp" name.
   procedure Save
     (Dir   : String;
      W     : T.E.Weights;
      State : T.Optimizer_State;
      Rope  : Vector_Access;
      Best  : Real)
     with Pre => W.Layers /= null and then State.M.Layers /= null
                 and then (W.Classifier = W.Token_Embedding)
                          = T.E.S.Cfg.Shared_Classifier
                 and then Rope /= null
                 and then Long_Long_Integer (Rope'Length)
                          = Model.Rope_Floats (T.E.S.Cfg);

   --  --init_from=resume: W, State, Rope and Best from the ckpt.bin at
   --  Path, as Save wrote them (Model.Open_Saved's checks, that its model
   --  is shaped as T.E.S.Cfg, and that no second moment is below 0 or a
   --  NaN).
   procedure Load_Saved
     (Path  : String;
      W     : out T.E.Weights;
      State : out T.Optimizer_State;
      Rope  : out Vector_Access;
      Best  : out Real);

end Llamada.Trainer;
