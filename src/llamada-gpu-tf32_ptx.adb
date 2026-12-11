with Ada.Strings.Unbounded; use Ada.Strings.Unbounded;

package body Llamada.GPU.TF32_PTX is

   LF : constant Character := ASCII.LF;

   function Img (N : Natural) return String is
      S : constant String := Natural'Image (N);
   begin
      return S (S'First + 1 .. S'Last);
   end Img;

   --  One line of PTX, indented.
   function L (S : String) return String is ("  " & S & LF);

   --  tf32x3_mm (c, a, b, part, m, n, k, a_rs, a_cs, b_rs, b_cs, c_rs,
   --  c_cs, flags, tiles, chunk): C (i, j) := C0 (i, j) + the
   --  sum over k of A (i, k) * B (k, j), for i < m, j < n, where element
   --  (i, j) of a matrix X is X's float at i * x_rs + j * x_cs: one kernel
   --  for the forward matmul and both backward ones, which differ only in
   --  their strides.  C0 is C's own value with flags bit 0, else 0.
   --
   --  A block of 128 threads (four warps) computes a 64 by 32 tile of C:
   --  warp w its rows 16 w .. 16 w + 15, in four 16 by 8 tiles, each
   --  thread holding four of each tile's sums (mma's C fragment).  For
   --  each 32 of the sum's terms, the block copies A's 64 by 32 and B's
   --  32 by 32 into shared memory, each float x split there into two
   --  TF32s: hi, x rounded to TF32 (cvt.rna: 10 bits after the point, to
   --  nearest, ties away from zero), and lo, x - hi (exact in float)
   --  rounded to TF32.  For each 8 of the 32 terms and each tile, each
   --  warp then runs mma.sync.m16n8k8 three times from zero, adding
   --  lo_a * hi_b, hi_a * lo_b and hi_a * hi_b (lo_a * lo_b is left out):
   --  a product then loses about 3 * 2^-22 of itself to TF32, against
   --  2^-10 with hi alone.  The 8 terms' sum is added to the thread's
   --  running sum in float, rounded to nearest (add.rn), as the CPU adds:
   --  the tensor cores cut their sums toward zero, so that a running sum
   --  kept in them would lose a little each time, always the same way.
   --  Shared rows are 36 words apart, so that the 32 threads of a warp
   --  reading a fragment hit 32 different banks.  A copy reads along
   --  whichever of the matrix's strides is 1, so that a warp reads
   --  consecutive floats.  Each of C's sums stays in one thread's
   --  registers for its whole length, added to in the same order on every
   --  run: no atomics, so the result never depends on timing.
   --
   --  Split sums (flags bit 2): block row y is tile y mod tiles of C's
   --  rows and chunk q = y / tiles of the sum, its terms q * chunk ..
   --  q * chunk + chunk - 1 (chunk a multiple of 32), and the block writes
   --  its partial sums to part, chunk after chunk, each m by n, for
   --  tf32_reduce to add.  Without it, tiles is the number of tiles and
   --  chunk at least k.
   function Matmul_Kernel return String is
      R : Unbounded_String;

      procedure Add (S : String) is
      begin
         Append (R, L (S));
      end Add;

      procedure Label (S : String) is
      begin
         Append (R, S & ":" & LF);
      end Label;

      --  Accumulator register of tile T's element I.
      function C (T, I : Natural) return String is ("%c" & Img (4 * T + I));

      --  The row register of element I of a tile (rows g, g + 8).
      function Row (I : Natural) return String is
        (if I < 2 then "%r25" else "%r26");

      --  %r54 := the column of tile T's element I.
      procedure Column (T, I : Natural) is
      begin
         Add ("add.u32 %r54, %r27, " & Img (8 * T + I mod 2) & ";");
      end Column;

      --  %p5 := (the row, column) is inside C.
      procedure Inside (I : Natural) is
      begin
         Add ("setp.lt.u32 %p5, " & Row (I) & ", %r1;");
         Add ("setp.lt.u32 %p6, %r54, %r2;");
         Add ("and.pred %p5, %p5, %p6;");
      end Inside;

      --  %rd5 := the address of C (row, %r54).
      procedure C_Address (I : Natural) is
      begin
         Add ("mul.lo.u32 %r55, " & Row (I) & ", %r8;");
         Add ("mad.lo.u32 %r55, %r54, %r9, %r55;");
         Add ("mul.wide.u32 %rd5, %r55, 4;");
         Add ("add.u64 %rd5, %rd1, %rd5;");
      end C_Address;

      MMA : constant String :=
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 ";

      --  Copy this 32 of the terms' part of X (A with 64 rows and 2048
      --  floats, or B with 32 columns and 1024) into shared memory.
      procedure Stage (Is_A : Boolean) is
         P     : constant String := (if Is_A then "SA" else "SB");
         Total : constant String := (if Is_A then "2048" else "1024");
      begin
         Add ("mov.u32 %r42, %r13;");
         Label (P);
         --  Element e of the copy: its row (of A) or column (of B) %r43,
         --  and its term %r44, the term fastest where the matrix's term
         --  stride is 1.
         Add ("@" & (if Is_A then "%p1" else "%p2") & " bra " & P & "K;");
         if Is_A then
            Add ("and.b32 %r43, %r42, 63;");
            Add ("shr.u32 %r44, %r42, 6;");
         else
            Add ("and.b32 %r43, %r42, 31;");
            Add ("shr.u32 %r44, %r42, 5;");
         end if;
         Add ("bra " & P & "I;");
         Label (P & "K");
         Add ("shr.u32 %r43, %r42, 5;");
         Add ("and.b32 %r44, %r42, 31;");
         Label (P & "I");
         --  %r45: the row (column) in the matrix; %r46: the term.  Past
         --  the matrix or the chunk, the float is 0.
         Add ("add.u32 %r45, " & (if Is_A then "%r22" else "%r18")
              & ", %r43;");
         Add ("add.u32 %r46, %r40, %r44;");
         Add ("mov.f32 %f1, 0f00000000;");
         Add ("setp.lt.u32 %p5, %r45, " & (if Is_A then "%r1" else "%r2")
              & ";");
         Add ("setp.lt.u32 %p6, %r46, %r24;");
         Add ("and.pred %p5, %p5, %p6;");
         Add ("@!%p5 bra " & P & "S;");
         if Is_A then
            Add ("mul.lo.u32 %r47, %r45, %r4;");
            Add ("mad.lo.u32 %r47, %r46, %r5, %r47;");
         else
            Add ("mul.lo.u32 %r47, %r46, %r6;");
            Add ("mad.lo.u32 %r47, %r45, %r7, %r47;");
         end if;
         Add ("mul.wide.u32 %rd5, %r47, 4;");
         Add ("add.u64 %rd5, " & (if Is_A then "%rd2" else "%rd3")
              & ", %rd5;");
         Add ("ld.global.f32 %f1, [%rd5];");
         Label (P & "S");
         --  Shared word row * 36 + term: hi, and lo.
         Add ("cvt.rna.tf32.f32 %r48, %f1;");
         Add ("mad.lo.u32 %r49, %r43, 36, %r44;");
         Add ("shl.b32 %r49, %r49, 2;");
         Add ("add.u32 %r50, " & (if Is_A then "%r28" else "%r29")
              & ", %r49;");
         Add ("st.shared.b32 [%r50], %r48;");
         Add ("mov.b32 %f2, %r48;");
         Add ("sub.rn.f32 %f3, %f1, %f2;");
         Add ("cvt.rna.tf32.f32 %r51, %f3;");
         Add ("add.u32 %r52, " & (if Is_A then "%r30" else "%r31")
              & ", %r49;");
         Add ("st.shared.b32 [%r52], %r51;");
         Add ("add.u32 %r42, %r42, 128;");
         Add ("setp.lt.u32 %p5, %r42, " & Total & ";");
         Add ("@%p5 bra " & P & ";");
      end Stage;

      --  The warp's multiply-adds for the 8 terms at Step (0 .. 3) of the
      --  32 in shared memory.
      procedure Multiply (Step : Natural) is
         O : constant Natural := 32 * Step;   --  bytes along a row

         function At_Offset (Base : String; Bytes : Natural) return String
         is ("[" & Base & "+" & Img (Bytes) & "]");
      begin
         --  A's fragment: rows g and g + 8 (1152 bytes on), terms t and
         --  t + 4 (16 bytes on).
         Add ("ld.shared.b32 %a0, " & At_Offset ("%r32", O) & ";");
         Add ("ld.shared.b32 %a1, " & At_Offset ("%r32", O + 1152) & ";");
         Add ("ld.shared.b32 %a2, " & At_Offset ("%r32", O + 16) & ";");
         Add ("ld.shared.b32 %a3, " & At_Offset ("%r32", O + 1168) & ";");
         Add ("ld.shared.b32 %al0, " & At_Offset ("%r34", O) & ";");
         Add ("ld.shared.b32 %al1, " & At_Offset ("%r34", O + 1152) & ";");
         Add ("ld.shared.b32 %al2, " & At_Offset ("%r34", O + 16) & ";");
         Add ("ld.shared.b32 %al3, " & At_Offset ("%r34", O + 1168) & ";");
         for T in 0 .. 3 loop
            declare
               B : constant Natural := O + 1152 * T;  --  tile T's columns
               D : constant String := "{%d0, %d1, %d2, %d3}";
            begin
               --  B's fragment: column g, terms t and t + 4.
               Add ("ld.shared.b32 %b0, " & At_Offset ("%r33", B) & ";");
               Add ("ld.shared.b32 %b1, " & At_Offset ("%r33", B + 16)
                    & ";");
               Add ("ld.shared.b32 %bl0, " & At_Offset ("%r35", B) & ";");
               Add ("ld.shared.b32 %bl1, " & At_Offset ("%r35", B + 16)
                    & ";");
               --  The 8 terms' sum, from zero (%z), in %d.
               Add (MMA & D & ", {%al0, %al1, %al2, %al3}, {%b0, %b1}, "
                    & "{%z0, %z1, %z2, %z3};");
               Add (MMA & D & ", {%a0, %a1, %a2, %a3}, {%bl0, %bl1}, "
                    & D & ";");
               Add (MMA & D & ", {%a0, %a1, %a2, %a3}, {%b0, %b1}, " & D
                    & ";");
               for I in 0 .. 3 loop
                  Add ("add.rn.f32 " & C (T, I) & ", " & C (T, I) & ", %d"
                       & Img (I) & ";");
               end loop;
            end;
         end loop;
      end Multiply;

   begin
      Append
        (R,
         ".visible .entry tf32x3_mm (.param .u64 p_c, .param .u64 p_a,"
         & LF
         & "    .param .u64 p_b, .param .u64 p_part, .param .u32 p_m,"
         & LF
         & "    .param .u32 p_n, .param .u32 p_k, .param .u32 p_ars,"
         & LF
         & "    .param .u32 p_acs, .param .u32 p_brs, .param .u32 p_bcs,"
         & LF
         & "    .param .u32 p_crs, .param .u32 p_ccs, .param .u32 p_flags,"
         & LF
         & "    .param .u32 p_tiles, .param .u32 p_chunk)" & LF
         & "{" & LF);
      Add (".reg .pred %p<8>;");
      Add (".reg .b32 %r<60>;");
      Add (".reg .f32 %f<4>;");
      Add (".reg .f32 %c<16>;");
      Add (".reg .f32 %d<4>;");
      Add (".reg .f32 %z<4>;");
      Add (".reg .b32 %a<4>;");
      Add (".reg .b32 %b<2>;");
      Add (".reg .b32 %al<4>;");
      Add (".reg .b32 %bl<2>;");
      Add (".reg .b64 %rd<6>;");
      Add ("ld.param.u64 %rd1, [p_c];");
      Add ("ld.param.u64 %rd2, [p_a];");
      Add ("ld.param.u64 %rd3, [p_b];");
      Add ("ld.param.u64 %rd4, [p_part];");
      Add ("cvta.to.global.u64 %rd1, %rd1;");
      Add ("cvta.to.global.u64 %rd2, %rd2;");
      Add ("cvta.to.global.u64 %rd3, %rd3;");
      Add ("cvta.to.global.u64 %rd4, %rd4;");
      Add ("ld.param.u32 %r1, [p_m];");
      Add ("ld.param.u32 %r2, [p_n];");
      Add ("ld.param.u32 %r3, [p_k];");
      Add ("ld.param.u32 %r4, [p_ars];");
      Add ("ld.param.u32 %r5, [p_acs];");
      Add ("ld.param.u32 %r6, [p_brs];");
      Add ("ld.param.u32 %r7, [p_bcs];");
      Add ("ld.param.u32 %r8, [p_crs];");
      Add ("ld.param.u32 %r9, [p_ccs];");
      Add ("ld.param.u32 %r10, [p_flags];");
      Add ("ld.param.u32 %r11, [p_tiles];");
      Add ("ld.param.u32 %r12, [p_chunk];");
      --  Thread: %r13 its number, %r14 its warp, %r15 its lane, %r16 the
      --  lane's group g, %r17 its place t in the group.
      Add ("mov.u32 %r13, %tid.x;");
      Add ("shr.u32 %r14, %r13, 5;");
      Add ("and.b32 %r15, %r13, 31;");
      Add ("shr.u32 %r16, %r15, 2;");
      Add ("and.b32 %r17, %r13, 3;");
      --  Block: %r18 its first column, %r20 its tile of rows, %r21 its
      --  chunk, %r22 its first row, %r23 .. %r24 its terms.
      Add ("mov.u32 %r18, %ctaid.x;");
      Add ("shl.b32 %r18, %r18, 5;");
      Add ("mov.u32 %r19, %ctaid.y;");
      Add ("rem.u32 %r20, %r19, %r11;");
      Add ("div.u32 %r21, %r19, %r11;");
      Add ("shl.b32 %r22, %r20, 6;");
      Add ("mul.lo.u32 %r23, %r21, %r12;");
      Add ("add.u32 %r24, %r23, %r12;");
      Add ("min.u32 %r24, %r24, %r3;");
      --  %p1, %p2: A's, B's term stride is 1; %p3: split; %p4: start
      --  from C (not when split: tf32_reduce adds C).
      Add ("setp.eq.u32 %p1, %r5, 1;");
      Add ("setp.eq.u32 %p2, %r6, 1;");
      Add ("and.b32 %r36, %r10, 4;");
      Add ("setp.ne.u32 %p3, %r36, 0;");
      Add ("and.b32 %r36, %r10, 1;");
      Add ("setp.ne.u32 %p4, %r36, 0;");
      Add ("not.pred %p5, %p3;");
      Add ("and.pred %p4, %p4, %p5;");
      --  The thread's rows %r25 and %r26 (8 below), its first column %r27.
      Add ("shl.b32 %r36, %r14, 4;");
      Add ("add.u32 %r25, %r22, %r36;");
      Add ("add.u32 %r25, %r25, %r16;");
      Add ("add.u32 %r26, %r25, 8;");
      Add ("shl.b32 %r36, %r17, 1;");
      Add ("add.u32 %r27, %r18, %r36;");
      --  Shared memory: %r28 A's (hi), %r29 B's, %r30 and %r31 their lo;
      --  the fragments' first words: %r32 A's, row 16 w + g, term t;
      --  %r33 B's, column g, term t; %r34, %r35 the lo ones.
      Add ("mov.u32 %r28, sa;");
      Add ("mov.u32 %r29, sb;");
      Add ("mov.u32 %r30, sal;");
      Add ("mov.u32 %r31, sbl;");
      for I in 0 .. 3 loop
         Add ("mov.f32 %z" & Img (I) & ", 0f00000000;");
      end loop;
      Add ("shl.b32 %r36, %r14, 4;");
      Add ("add.u32 %r36, %r36, %r16;");
      Add ("mad.lo.u32 %r36, %r36, 36, %r17;");
      Add ("shl.b32 %r36, %r36, 2;");
      Add ("add.u32 %r32, %r28, %r36;");
      Add ("add.u32 %r34, %r30, %r36;");
      Add ("mad.lo.u32 %r37, %r16, 36, %r17;");
      Add ("shl.b32 %r37, %r37, 2;");
      Add ("add.u32 %r33, %r29, %r37;");
      Add ("add.u32 %r35, %r31, %r37;");
      --  The sums start at C's values, or at 0.
      for T in 0 .. 3 loop
         for I in 0 .. 3 loop
            declare
               Done : constant String := "I" & Img (4 * T + I);
            begin
               Add ("mov.f32 " & C (T, I) & ", 0f00000000;");
               Add ("@!%p4 bra " & Done & ";");
               Column (T, I);
               Inside (I);
               Add ("@!%p5 bra " & Done & ";");
               C_Address (I);
               Add ("ld.global.f32 " & C (T, I) & ", [%rd5];");
               Label (Done);
            end;
         end loop;
      end loop;
      --  For each 32 of the terms, %r40 the first.
      Add ("mov.u32 %r40, %r23;");
      Label ("KLOOP");
      Add ("setp.ge.u32 %p5, %r40, %r24;");
      Add ("@%p5 bra KDONE;");
      Add ("bar.sync 0;");   --  the last 32's fragments all read
      Stage (Is_A => True);
      Stage (Is_A => False);
      Add ("bar.sync 0;");   --  this 32 all copied
      for Step in 0 .. 3 loop
         Multiply (Step);
      end loop;
      Add ("add.u32 %r40, %r40, 32;");
      Add ("bra KLOOP;");
      Label ("KDONE");
      --  Each sum to C, or with a split, to its chunk's partial sums.
      for T in 0 .. 3 loop
         for I in 0 .. 3 loop
            declare
               N    : constant String := Img (4 * T + I);
               Done : constant String := "O" & N;
               Part : constant String := "P" & N;
            begin
               Column (T, I);
               Inside (I);
               Add ("@!%p5 bra " & Done & ";");
               Add ("@%p3 bra " & Part & ";");
               C_Address (I);
               Add ("st.global.f32 [%rd5], " & C (T, I) & ";");
               Add ("bra " & Done & ";");
               Label (Part);
               Add ("mad.lo.u32 %r55, %r21, %r1, " & Row (I) & ";");
               Add ("mad.lo.u32 %r55, %r55, %r2, %r54;");
               Add ("mul.wide.u32 %rd5, %r55, 4;");
               Add ("add.u64 %rd5, %rd4, %rd5;");
               Add ("st.global.f32 [%rd5], " & C (T, I) & ";");
               Label (Done);
            end;
         end loop;
      end loop;
      Add ("ret;");
      Append (R, "}" & LF);
      return To_String (R);
   end Matmul_Kernel;

   --  tf32_reduce (c, part, m, n, c_rs, c_cs, chunks, flags): thread
   --  i * n + j: C (i, j) := C0 (i, j) + each chunk's partial sum, in
   --  chunk order, added in double and rounded to float once; an infinity
   --  becomes the largest float of its sign (as Math.To_Real).  C0 as in
   --  tf32x3_mm.
   Reduce : constant String :=
     ".visible .entry tf32_reduce (.param .u64 p_c, .param .u64 p_part,"
     & LF
     & "    .param .u32 p_m, .param .u32 p_n, .param .u32 p_crs," & LF
     & "    .param .u32 p_ccs, .param .u32 p_chunks, .param .u32 p_flags)"
     & LF
     & "{" & LF
     & L (".reg .pred %p<4>;")
     & L (".reg .b32 %r<20>;")
     & L (".reg .f32 %f<6>;")
     & L (".reg .f64 %fd<4>;")
     & L (".reg .b64 %rd<8>;")
     & L ("ld.param.u64 %rd1, [p_c];")
     & L ("ld.param.u64 %rd2, [p_part];")
     & L ("cvta.to.global.u64 %rd1, %rd1;")
     & L ("cvta.to.global.u64 %rd2, %rd2;")
     & L ("ld.param.u32 %r1, [p_m];")
     & L ("ld.param.u32 %r2, [p_n];")
     & L ("ld.param.u32 %r3, [p_crs];")
     & L ("ld.param.u32 %r4, [p_ccs];")
     & L ("ld.param.u32 %r7, [p_chunks];")
     & L ("ld.param.u32 %r8, [p_flags];")
     & L ("mov.u32 %r5, %ctaid.x;")
     & L ("mov.u32 %r6, %ntid.x;")
     & L ("mov.u32 %r9, %tid.x;")
     & L ("mad.lo.u32 %r9, %r5, %r6, %r9;")
     & L ("mul.lo.u32 %r10, %r1, %r2;")
     & L ("setp.ge.u32 %p1, %r9, %r10;")
     & L ("@%p1 bra RDONE;")
     & L ("div.u32 %r11, %r9, %r2;")
     & L ("rem.u32 %r12, %r9, %r2;")
     & L ("mul.lo.u32 %r13, %r11, %r3;")
     & L ("mad.lo.u32 %r13, %r12, %r4, %r13;")
     & L ("mul.wide.u32 %rd5, %r13, 4;")
     & L ("add.u64 %rd5, %rd1, %rd5;")
     & L ("mov.f64 %fd1, 0d0000000000000000;")
     & L ("and.b32 %r14, %r8, 1;")
     & L ("setp.eq.u32 %p2, %r14, 0;")
     & L ("@%p2 bra RSUM;")
     & L ("ld.global.f32 %f1, [%rd5];")
     & L ("cvt.f64.f32 %fd1, %f1;")
     & "RSUM:" & LF
     --  %rd6: chunk 0's partial sum; %rd7: m * n floats, a chunk's
     & L ("mul.wide.u32 %rd6, %r9, 4;")
     & L ("add.u64 %rd6, %rd2, %rd6;")
     & L ("mul.wide.u32 %rd7, %r10, 4;")
     & L ("mov.u32 %r15, 0;")
     & "RLOOP:" & LF
     & L ("ld.global.f32 %f2, [%rd6];")
     & L ("cvt.f64.f32 %fd2, %f2;")
     & L ("add.rn.f64 %fd1, %fd1, %fd2;")
     & L ("add.u64 %rd6, %rd6, %rd7;")
     & L ("add.u32 %r15, %r15, 1;")
     & L ("setp.lt.u32 %p3, %r15, %r7;")
     & L ("@%p3 bra RLOOP;")
     & L ("cvt.rn.f32.f64 %f3, %fd1;")
     & L ("abs.f32 %f4, %f3;")
     & L ("setp.eq.f32 %p3, %f4, 0f7F800000;")
     & L ("mov.b32 %r16, %f3;")
     & L ("and.b32 %r16, %r16, 0x80000000;")
     & L ("or.b32 %r16, %r16, 0x7F7FFFFF;")
     & L ("mov.b32 %f5, %r16;")
     & L ("selp.f32 %f3, %f5, %f3, %p3;")
     & L ("st.global.f32 [%rd5], %f3;")
     & "RDONE:" & LF
     & L ("ret;")
     & "}" & LF;

   function Text return String is
     (".version 7.0" & LF
      & ".target sm_80" & LF
      & ".address_size 64" & LF
      --  Shared memory: A's 64 rows and B's 32 columns, 36 words a row
      --  (32 terms and 4 to spread the banks), hi and lo.
      & ".shared .align 16 .b32 sa[2304];" & LF
      & ".shared .align 16 .b32 sb[1152];" & LF
      & ".shared .align 16 .b32 sal[2304];" & LF
      & ".shared .align 16 .b32 sbl[1152];" & LF
      & Matmul_Kernel
      & Reduce);

end Llamada.GPU.TF32_PTX;
