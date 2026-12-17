//TEST:INTERPRET(filecheck=CHECK):

// Regression test for autodiff of unary `-` (`neg()`) on a user-defined
// `IFloat` + `IDifferentiable` type. The forward and reverse derivatives of
// `-(x * x)` must produce the negated primal and tangent values instead of
// zeros: fwd at x=3, d=1 is (-9, -6), and the rev tangent at x=3 with seed 1
// is -6.

struct MyFloat : IFloat, IDifferentiable
{
    float v;
    [Differentiable] __init(float value) { v = value; }
    [Differentiable] __init(MyFloat other) { v = other.v; }
    [Differentiable] float toFloat() { return v; }
    [Differentiable] MyFloat add(MyFloat o) { return MyFloat(v + o.v); }
    [Differentiable] MyFloat sub(MyFloat o) { return MyFloat(v - o.v); }
    [Differentiable] MyFloat mul(MyFloat o) { return MyFloat(v * o.v); }
    [Differentiable] MyFloat div(MyFloat o) { return MyFloat(v / o.v); }
    [Differentiable] MyFloat mod(MyFloat o) { return MyFloat(v % o.v); }
    [Differentiable] MyFloat neg() { return MyFloat(-v); }
    [Differentiable] MyFloat scale<T : __BuiltinFloatingPointType>(T s) { return MyFloat(v * s.toFloat()); }
    bool equals(MyFloat o) { return v == o.v; }
    bool lessThan(MyFloat o) { return v < o.v; }
    bool lessThanOrEquals(MyFloat o) { return v <= o.v; }
}

[Differentiable]
MyFloat squareNeg(MyFloat x) { return -(x * x); }

void main()
{
    let fwdNeg = fwd_diff(squareNeg)(diffPair(MyFloat(3.0), MyFloat(1.0)));
    //CHECK: -9 -6
    printf("%d %d\n", (int)fwdNeg.p.v, (int)fwdNeg.d.v);

    DifferentialPair<MyFloat> dpx = diffPair(MyFloat(3.0), MyFloat(0.0));
    bwd_diff(squareNeg)(dpx, MyFloat(1.0));
    //CHECK: -6
    printf("%d\n", (int)dpx.d.v);
}
