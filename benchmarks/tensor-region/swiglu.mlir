#id = affine_map<(i) -> (i)>
func.func @swiglu(%gate: memref<?xf32>, %up: memref<?xf32>, %out: memref<?xf32>) attributes {llvm.emit_c_interface} {
  %g = bufferization.to_tensor %gate restrict : memref<?xf32> to tensor<?xf32>
  %u = bufferization.to_tensor %up restrict : memref<?xf32> to tensor<?xf32>
  %c0 = arith.constant 0 : index
  %n = tensor.dim %g, %c0 : tensor<?xf32>
  %empty = tensor.empty(%n) : tensor<?xf32>
  %a = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
    ins(%g : tensor<?xf32>) outs(%empty : tensor<?xf32>) {
    ^bb0(%x: f32, %unused: f32):
      %one = arith.constant 1.0 : f32
      %neg = arith.negf %x : f32
      %exp = math.exp %neg : f32
      %den = arith.addf %one, %exp : f32
      %silu = arith.divf %x, %den : f32
      linalg.yield %silu : f32
  } -> tensor<?xf32>
  %y = linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel"]}
    ins(%a, %u : tensor<?xf32>, tensor<?xf32>) outs(%empty : tensor<?xf32>) {
    ^bb0(%x: f32, %v: f32, %unused: f32):
      %z = arith.mulf %x, %v : f32
      linalg.yield %z : f32
  } -> tensor<?xf32>
  bufferization.materialize_in_destination %y in restrict writable %out : (tensor<?xf32>, memref<?xf32>) -> ()
  return
}
