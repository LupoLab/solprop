Fixed a GPU run aborting with `Kokkos::RangePolicy bound type error` on a state of more
than 2³¹ elements, such as 288 × 288 points on 27 648 bins (#991).
