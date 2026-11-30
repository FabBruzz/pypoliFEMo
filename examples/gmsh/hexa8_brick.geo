// Gmsh -> pypoliFEMo: one Hexa8 solid with material and SPC groups.
SetFactory("OpenCASCADE");
Box(1) = {0, 0, 0, 1, 1, 1};
Transfinite Curve{:} = 2;
Transfinite Surface{:};
Recombine Surface{:};
Transfinite Volume{1};
Physical Volume("MAT_STEEL") = {1};
Physical Surface("BC_FIXED") = {1};
Mesh 3;
