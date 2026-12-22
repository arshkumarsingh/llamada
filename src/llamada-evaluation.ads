with Llamada.Data;
with Llamada.Training;

--  train.py's estimate_loss: model.py's loss on the windows of a split,
--  each window Seq_Len + 1 ids of a pretokenized shard, x its first
--  Seq_Len and y its last Seq_Len (each target the id after its input).
generic
   with package T is new Llamada.Training (<>);
package Llamada.Evaluation is

   use type T.E.Layer_Array_Ref;
   use type T.Layer_Activations_Ref;

   type Loss_Array is array (Positive range <>) of Real;

   --  Mean is the loss of the window at Starts (K) of Ids, as
   --  Window_Losses computes it, with A's room (allocated; on the GPU,
   --  with On, its own workspace there).  Raises Data.Format_Error as
   --  Window_Losses does.  Llamada.Trainer's Estimate_Loss calls it with
   --  its tasks' activations.
   procedure Window_Loss
     (W      : T.E.Weights;
      A      : in out T.Activations;
      Ids    : Data.Id_Array;
      Starts : Data.Offset_Array;
      K      : Positive;
      Mean   : out Real;
      On     : access constant T.Device_Weights := null)
     with Pre => K in Starts'Range
                 and then W.Layers /= null
                 and then A.Layers /= null;

   --  Losses (K) is the loss of the window at Starts (K) of Ids: T.Loss's
   --  Mean (the mean of F.cross_entropy over its positions) after
   --  T.Forward on x.  Up to Workers tasks at once, each with its own
   --  activations; a window's loss is the same whatever Workers is.
   --  Raises Data.Format_Error for a window that runs past the shard or an
   --  id the model's vocabulary lacks.  On, when not null, runs the forward
   --  passes and the loss on the GPU (T.Forward, T.Loss), with the same
   --  bits.
   --  scripts/check.ps1, piece "validation", checks it against model.py,
   --  and piece "gpu" the GPU's against the CPU's.
   procedure Window_Losses
     (W       : T.E.Weights;
      Ids     : Data.Id_Array;
      Starts  : Data.Offset_Array;
      Workers : Positive;
      Losses  : out Loss_Array;
      On      : access constant T.Device_Weights := null)
     with Pre => Losses'First = Starts'First
                 and then Losses'Last = Starts'Last
                 and then W.Layers /= null;

end Llamada.Evaluation;
