with Llamada.Model;

--  Never called: GNATprove analyses the typed kernels through this.  It
--  instantiates Llamada.Shapes, and with it every kernel the engine uses,
--  for an arbitrary Config that Read_Config would accept, so the proofs of
--  Llamada.Generic_Kernels hold for every checkpoint llamada can load.
--  (Llamada.Kernels, the Natural instances, is analysed as well.)
procedure Llamada.Kernel_Proofs (Cfg : Llamada.Model.Config)
  with SPARK_Mode,
       Pre => Llamada.Model.Valid (Cfg);