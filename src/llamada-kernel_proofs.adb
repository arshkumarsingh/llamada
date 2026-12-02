with Llamada.Shapes;

procedure Llamada.Kernel_Proofs (Cfg : Llamada.Model.Config)
  with SPARK_Mode
is
   pragma Warnings
     (GNATprove, Off, "subprogram ""Kernel_Proofs"" has no effect",
      Reason => "it exists to be analysed, not run");

   package Shape is new Llamada.Shapes (Cfg);
   pragma Unreferenced (Shape);
begin
   null;
end Llamada.Kernel_Proofs;