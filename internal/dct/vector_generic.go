//go:build !goexperiment.simd || !amd64 || nosimd

package dct

func (t *pass) run(dr, di, sr, si []float32) { t.runGo(dr, di, sr, si) }
func (p *Plan) before(re, im, src []float32) { p.beforeGo(re, im, src, 0) }
func (p *Plan) after(dst, re, im []float32)  { p.afterGo(dst, re, im, 0) }
