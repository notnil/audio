//go:build !goexperiment.simd || !amd64 || nosimd

package dct

func (t *pass) run(dr, di, sr, si []float32) { t.runGo(dr, di, sr, si) }
func (p *Plan) before(re, im, src []float32) { p.beforeGo(re, im, src, 0) }
func (p *Plan) after(dst, re, im []float32)  { p.afterGo(dst, re, im, 0) }

func (p *Plan) beforeEight(re, im, src []float32, back bool) {
	p.beforeEightGo(re, im, src, back)
}
func (p *Plan) afterEight(dst, re, im []float32) { p.afterEightGo(dst, re, im) }

// Columns sets dst[8·i+j] to src[stride·j+i], for as many i as there is room, which must be a
// multiple of eight.
func Columns(dst, src []float32, stride int) { columnsGo(dst, src, stride) }

// Rows is the opposite of Columns: it sets dst[stride·j+i] to src[8·i+j].
func Rows(dst, src []float32, stride int) { rowsGo(dst, src, stride) }
