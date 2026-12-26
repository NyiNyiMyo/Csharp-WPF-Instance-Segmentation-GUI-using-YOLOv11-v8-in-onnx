// =====================================================================================
//  Makers - YOLO Instance Segmentation WPF (ONNX) GPU
//  Folder / project name : gui_seg_onnx_gpu_video_WPF
//
//  ALL application logic is in this single file:
//    1) YoloEngine        - ONNX session (created ONCE), fast pre/post-processing
//    2) MainWindow        - 4 modes: Image, Webcam, Video, Folder (2x2 grid)
//  Design lives in App.xaml (dark theme / control templates) and MainWindow.xaml (layout).
// =====================================================================================
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;

// WPF and OpenCvSharp both define Point / Size / Rect -> pin them to OpenCvSharp in this file.
using Point = OpenCvSharp.Point;
using Rect = OpenCvSharp.Rect;
using Size = OpenCvSharp.Size;

namespace gui_seg_onnx_gpu_video_WPF
{
    // =================================================================================
    //  1) INFERENCE ENGINE
    // =================================================================================
    internal sealed class InferenceSettings
    {
        public float Conf = 0.30f;      // detection confidence threshold
        public float MaskThr = 0.50f;   // mask binarization threshold
        public float Iou = 0.45f;       // NMS IoU threshold
        public float Alpha = 0.80f;     // mask opacity
        public bool ShowMasks = true;
        public bool ShowBoxes = true;
        public bool ShowLabels = true;
        public bool ShowFps = true;     // FPS overlay (webcam / video)
    }

    internal sealed class Det
    {
        public float X1, Y1, X2, Y2, Score;
        public int Cls, Idx;
    }

    internal sealed class YoloEngine : IDisposable
    {
        private static readonly string[] COCO =
        {
            "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
            "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
            "elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee","skis","snowboard",
            "sports ball","kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle","wine glass",
            "cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza","donut",
            "cake","chair","sofa","potted plant","bed","dining table","toilet","tv","laptop","mouse","remote","keyboard",
            "cell phone","microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear",
            "hair drier","toothbrush"
        };

        private readonly object _gate = new object();
        private InferenceSession _session;
        private string _inputName;
        private string _detName, _protoName;
        private string[] _outputNames;
        private float[] _input;                 // reused input buffer (no per-frame allocation)
        private float[] _best; private int[] _cls;
        private Dictionary<int, string> _names; // class names from model metadata (if present)
        private bool _disposed;

        public string ModelPath, ModelName, DeviceName, FallbackReason;
        public int InW = 640, InH = 640;

        public static YoloEngine Load(string path)
        {
            var e = new YoloEngine { ModelPath = path, ModelName = Path.GetFileName(path) };
            InferenceSession s = null;
            try
            {
                var o = new SessionOptions { GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL };
                o.AppendExecutionProvider_CUDA(0);
                s = new InferenceSession(path, o);
                e.DeviceName = "GPU (CUDA)";
            }
            catch (Exception ex)
            {
                s?.Dispose();
                e.FallbackReason = ex.Message;
                var o = new SessionOptions { GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL };
                s = new InferenceSession(path, o);
                e.DeviceName = "CPU";
            }
            e._session = s;
            e._inputName = s.InputMetadata.Keys.First();

            var dims = s.InputMetadata[e._inputName].Dimensions;
            if (dims.Length == 4)
            {
                if (dims[2] > 0) e.InH = dims[2];
                if (dims[3] > 0) e.InW = dims[3];
            }
            e._input = new float[3 * e.InW * e.InH];

            foreach (var kv in s.OutputMetadata)
            {
                if (kv.Value.Dimensions.Length == 3 && e._detName == null) e._detName = kv.Key;
                else if (kv.Value.Dimensions.Length == 4 && e._protoName == null) e._protoName = kv.Key;
            }
            if (e._detName == null) throw new InvalidOperationException("Model has no [1,C,N] detection output.");
            e._outputNames = e._protoName != null ? new[] { e._detName, e._protoName } : new[] { e._detName };

            try
            {
                if (s.ModelMetadata.CustomMetadataMap.TryGetValue("names", out var raw))
                {
                    var rx = new Regex(@"(\d+)\s*:\s*(?:'([^']*)'|""([^""]*)"")");
                    var d = new Dictionary<int, string>();
                    foreach (Match m in rx.Matches(raw))
                        d[int.Parse(m.Groups[1].Value)] = m.Groups[2].Success ? m.Groups[2].Value : m.Groups[3].Value;
                    if (d.Count > 0) e._names = d;
                }
            }
            catch { }

            // warm-up: first GPU run is slow (kernel selection); do it now, not on the first user frame
            try
            {
                using (var gray = new Mat(480, 640, MatType.CV_8UC3, new Scalar(114, 114, 114)))
                using (var o = e.Process(gray, new InferenceSettings(), out _, out _)) { }
            }
            catch { }
            return e;
        }

        public string ModelSummary => $"Input {InW}×{InH}  ·  {(_protoName != null ? "segmentation" : "detection only")}  ·  {(_names != null ? _names.Count + " named classes" : "COCO/generic labels")}";

        private string Label(int id, int nc)
        {
            if (_names != null && _names.TryGetValue(id, out var n)) return n;
            if (nc == 80 && id < COCO.Length) return COCO[id];
            return "class " + id;
        }

        public void Dispose()
        {
            lock (_gate)
            {
                _disposed = true;
                _session?.Dispose();
                _session = null;
            }
        }

        private static ReadOnlyMemory<float> GetBuffer(Tensor<float> t)
        {
            if (t is DenseTensor<float> d) return d.Buffer;
            return t.ToArray();
        }

        // -------------------------------------------------------------------------
        //  Main entry: BGR Mat in  ->  annotated BGR Mat out (caller disposes)
        // -------------------------------------------------------------------------
        public Mat Process(Mat src, InferenceSettings cfg, out int count, out double ms)
        {
            lock (_gate)
            {
                if (_disposed) throw new ObjectDisposedException(nameof(YoloEngine));
                var sw = Stopwatch.StartNew();

                int W = src.Width, H = src.Height;
                float r = Math.Min((float)InW / W, (float)InH / H);
                int nw = Math.Max(1, (int)Math.Round(W * r));
                int nh = Math.Max(1, (int)Math.Round(H * r));
                int padL = (InW - nw) / 2, padT = (InH - nh) / 2;

                // ---- 1) preprocess: letterbox -> RGB -> float -> planar CHW (no per-pixel managed loops) ----
                using (var resized = new Mat())
                using (var padded = new Mat())
                using (var rgb = new Mat())
                using (var rgbF = new Mat())
                {
                    Cv2.Resize(src, resized, new Size(nw, nh), 0, 0, InterpolationFlags.Linear);
                    Cv2.CopyMakeBorder(resized, padded, padT, InH - nh - padT, padL, InW - nw - padL,
                                       BorderTypes.Constant, new Scalar(114, 114, 114));
                    Cv2.CvtColor(padded, rgb, ColorConversionCodes.BGR2RGB);
                    rgb.ConvertTo(rgbF, MatType.CV_32FC3, 1.0 / 255.0);
                    int plane = InW * InH;
                    Mat[] ch = Cv2.Split(rgbF);
                    try
                    {
                        for (int c = 0; c < 3; c++)
                            Marshal.Copy(ch[c].Data, _input, c * plane, plane);
                    }
                    finally { foreach (var m in ch) m.Dispose(); }
                }

                // ---- 2) run ONNX ----
                var tensor = new DenseTensor<float>(_input.AsMemory(), new[] { 1, 3, InH, InW });
                var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(_inputName, tensor) };
                using (var results = _session.Run(inputs, _outputNames))
                {
                    var outs = results.ToList();
                    var detT = outs[0].AsTensor<float>();
                    int[] dd = detT.Dimensions.ToArray();
                    bool cm = dd[1] <= dd[2];                 // channel-major [1,C,N] (normal) or [1,N,C]
                    int C = cm ? dd[1] : dd[2];
                    int N = cm ? dd[2] : dd[1];
                    var detBuf = GetBuffer(detT);

                    int nm = 0, mh = 0, mw = 0;
                    ReadOnlyMemory<float> protoBuf = default;
                    if (_protoName != null)
                    {
                        var pT = outs[1].AsTensor<float>();
                        int[] pd = pT.Dimensions.ToArray();
                        nm = pd[1]; mh = pd[2]; mw = pd[3];
                        protoBuf = GetBuffer(pT);
                    }
                    int nc = C - 4 - nm;
                    if (nc <= 0) throw new InvalidOperationException("Unexpected output layout.");

                    // ---- 3) decode + NMS ----
                    var dets = Decode(detBuf.Span, C, N, cm, cfg.Conf, nc);
                    dets.Sort((a, b) => b.Score.CompareTo(a.Score));
                    if (dets.Count > 500) dets.RemoveRange(500, dets.Count - 500);
                    var keep = Nms(dets, cfg.Iou, 100);
                    count = keep.Count;

                    Mat output = src.Clone();
                    if (keep.Count == 0)
                    {
                        ms = sw.Elapsed.TotalMilliseconds;
                        return output;
                    }

                    // box -> original image coordinates
                    int K = keep.Count;
                    var rects = new Rect[K];
                    var valid = new bool[K];
                    for (int k = 0; k < K; k++)
                    {
                        var d = keep[k];
                        float bx1 = Math.Max(0, Math.Min((d.X1 - padL) / r, W - 1));
                        float by1 = Math.Max(0, Math.Min((d.Y1 - padT) / r, H - 1));
                        float bx2 = Math.Max(0, Math.Min((d.X2 - padL) / r, W - 1));
                        float by2 = Math.Max(0, Math.Min((d.Y2 - padT) / r, H - 1));
                        int ix1 = (int)Math.Floor(bx1), iy1 = (int)Math.Floor(by1);
                        int ix2 = Math.Min(W, (int)Math.Ceiling(bx2)), iy2 = Math.Min(H, (int)Math.Ceiling(by2));
                        int rw = ix2 - ix1, rh = iy2 - iy1;
                        if (rw > 0 && rh > 0) { rects[k] = new Rect(ix1, iy1, rw, rh); valid[k] = true; }
                    }

                    // ---- 4) masks: ONE matrix multiply, then warp only each box region ----
                    if (_protoName != null && cfg.ShowMasks && nm > 0)
                    {
                        var ca = new float[K * nm];
                        var dspan = detBuf.Span;
                        for (int k = 0; k < K; k++)
                            for (int m = 0; m < nm; m++)
                                ca[k * nm + m] = cm ? dspan[(4 + nc + m) * N + keep[k].Idx]
                                                    : dspan[keep[k].Idx * C + 4 + nc + m];

                        using (var coef = new Mat(K, nm, MatType.CV_32FC1))
                        using (var protoMat = new Mat(nm, mh * mw, MatType.CV_32FC1))
                        using (var masksFlat = new Mat())
                        using (var empty = new Mat())
                        {
                            Marshal.Copy(ca, 0, coef.Data, ca.Length);
                            long bytes = (long)nm * mh * mw * sizeof(float);
                            unsafe
                            {
                                fixed (float* p = protoBuf.Span)
                                    System.Buffer.MemoryCopy(p, (void*)protoMat.Data, bytes, bytes);
                            }
                            Cv2.Gemm(coef, protoMat, 1.0, empty, 0.0, masksFlat);

                            float sx = (float)mw / InW, sy = (float)mh / InH;
                            float mt = Math.Clamp(cfg.MaskThr, 0.01f, 0.99f);
                            float logitThr = (float)Math.Log(mt / (1f - mt));   // threshold on logits => no sigmoid needed
                            double alpha = cfg.Alpha;

                            for (int k = 0; k < K; k++)
                            {
                                if (!valid[k]) continue;
                                var rect = rects[k];
                                using (var rowM = masksFlat.Row(k))
                                using (var logit = rowM.Reshape(1, mh))
                                using (var M = new Mat(2, 3, MatType.CV_64FC1))
                                using (var warped = new Mat())
                                using (var bin = new Mat())
                                using (var m8 = new Mat())
                                {
                                    double a = r * sx, b = r * sy;
                                    double tx = ((rect.X + 0.5) * r + padL) * sx - 0.5;
                                    double ty = ((rect.Y + 0.5) * r + padT) * sy - 0.5;
                                    M.Set<double>(0, 0, a); M.Set<double>(0, 1, 0); M.Set<double>(0, 2, tx);
                                    M.Set<double>(1, 0, 0); M.Set<double>(1, 1, b); M.Set<double>(1, 2, ty);

                                    Cv2.WarpAffine(logit, warped, M, new Size(rect.Width, rect.Height),
                                                   InterpolationFlags.Linear | InterpolationFlags.WarpInverseMap,
                                                   BorderTypes.Constant, new Scalar(-100));
                                    Cv2.Threshold(warped, bin, logitThr, 255, ThresholdTypes.Binary);
                                    bin.ConvertTo(m8, MatType.CV_8UC1);

                                    using (var roi = new Mat(output, rect))
                                    using (var color = new Mat(rect.Height, rect.Width, MatType.CV_8UC3, ColorFor(keep[k].Cls)))
                                    using (var blended = new Mat())
                                    {
                                        Cv2.AddWeighted(roi, 1.0 - alpha, color, alpha, 0.0, blended);
                                        blended.CopyTo(roi, m8);
                                    }
                                }
                            }
                        }
                    }

                    // ---- 5) boxes + labels (after all masks so text is never covered) ----
                    if (cfg.ShowBoxes || cfg.ShowLabels)
                    {
                        int th = Math.Max(2, (int)Math.Round(Math.Max(W, H) / 480.0));
                        double fs = 0.28 * th;
                        int lth = Math.Max(1, th - 1);
                        for (int k = 0; k < K; k++)
                        {
                            if (!valid[k]) continue;
                            var rect = rects[k];
                            var col = ColorFor(keep[k].Cls);
                            if (cfg.ShowBoxes) Cv2.Rectangle(output, rect, col, th);
                            if (cfg.ShowLabels)
                            {
                                string text = $"{Label(keep[k].Cls, nc)} {keep[k].Score:F2}";
                                var ts = Cv2.GetTextSize(text, HersheyFonts.HersheySimplex, fs, lth, out int bl);
                                int tx = Math.Max(0, Math.Min(rect.X, W - ts.Width - 6));
                                int top = rect.Y - ts.Height - bl - 4;
                                if (top < 0) top = rect.Y + 2;
                                Cv2.Rectangle(output, new Point(tx, top), new Point(tx + ts.Width + 6, top + ts.Height + bl + 4), col, -1);
                                Cv2.PutText(output, text, new Point(tx + 3, top + ts.Height + 1),
                                            HersheyFonts.HersheySimplex, fs, new Scalar(0, 0, 0), lth, LineTypes.AntiAlias);
                            }
                        }
                    }

                    ms = sw.Elapsed.TotalMilliseconds;
                    return output;
                }
            }
        }

        // channel loop is the OUTER loop => sequential memory access (much faster than per-anchor strided reads)
        private List<Det> Decode(ReadOnlySpan<float> d, int C, int N, bool cm, float conf, int nc)
        {
            if (_best == null || _best.Length != N) { _best = new float[N]; _cls = new int[N]; }
            Array.Fill(_best, -1f);
            Array.Clear(_cls, 0, _cls.Length);

            for (int j = 0; j < nc; j++)
            {
                int c = 4 + j;
                if (cm)
                {
                    var row = d.Slice(c * N, N);
                    for (int i = 0; i < N; i++)
                    {
                        float v = row[i];
                        if (v > _best[i]) { _best[i] = v; _cls[i] = j; }
                    }
                }
                else
                {
                    for (int i = 0; i < N; i++)
                    {
                        float v = d[i * C + c];
                        if (v > _best[i]) { _best[i] = v; _cls[i] = j; }
                    }
                }
            }

            var list = new List<Det>();
            for (int i = 0; i < N; i++)
            {
                if (_best[i] < conf) continue;
                float cx, cy, w, h;
                if (cm) { cx = d[i]; cy = d[N + i]; w = d[2 * N + i]; h = d[3 * N + i]; }
                else { int o = i * C; cx = d[o]; cy = d[o + 1]; w = d[o + 2]; h = d[o + 3]; }
                list.Add(new Det
                {
                    X1 = cx - w / 2f,
                    Y1 = cy - h / 2f,
                    X2 = cx + w / 2f,
                    Y2 = cy + h / 2f,
                    Score = _best[i],
                    Cls = _cls[i],
                    Idx = i
                });
            }
            return list;
        }

        private static List<Det> Nms(List<Det> sorted, float thr, int maxDet)
        {
            var keep = new List<Det>();
            var sup = new bool[sorted.Count];
            for (int i = 0; i < sorted.Count; i++)
            {
                if (sup[i]) continue;
                keep.Add(sorted[i]);
                if (keep.Count >= maxDet) break;
                for (int j = i + 1; j < sorted.Count; j++)
                {
                    if (sup[j] || sorted[j].Cls != sorted[i].Cls) continue;
                    if (Iou(sorted[i], sorted[j]) > thr) sup[j] = true;
                }
            }
            return keep;
        }

        private static float Iou(Det a, Det b)
        {
            float x1 = Math.Max(a.X1, b.X1), y1 = Math.Max(a.Y1, b.Y1);
            float x2 = Math.Min(a.X2, b.X2), y2 = Math.Min(a.Y2, b.Y2);
            float inter = Math.Max(0, x2 - x1) * Math.Max(0, y2 - y1);
            float aa = Math.Max(0, a.X2 - a.X1) * Math.Max(0, a.Y2 - a.Y1);
            float bb = Math.Max(0, b.X2 - b.X1) * Math.Max(0, b.Y2 - b.Y1);
            return inter / (aa + bb - inter + 1e-6f);
        }

        private static Scalar ColorFor(int id)
        {
            double h = (id * 0.61803398875) % 1.0, s = 0.75, v = 1.0;
            int i = (int)(h * 6); double f = h * 6 - i;
            double p = v * (1 - s), q = v * (1 - f * s), t = v * (1 - (1 - f) * s);
            double rr, gg, bb;
            switch (i % 6)
            {
                case 0: rr = v; gg = t; bb = p; break;
                case 1: rr = q; gg = v; bb = p; break;
                case 2: rr = p; gg = v; bb = t; break;
                case 3: rr = p; gg = q; bb = v; break;
                case 4: rr = t; gg = p; bb = v; break;
                default: rr = v; gg = p; bb = q; break;
            }
            return new Scalar(bb * 255, gg * 255, rr * 255);   // BGR
        }
    }

    // =================================================================================
    //  2) MAIN WINDOW
    // =================================================================================
    public partial class MainWindow
    {
        private enum Mode { Image, Webcam, Video, Folder }
        private enum Kind { Info, Ok, Warn, Error }
        private sealed class CamInfo { public int Index; public string Name; }

        private static readonly string[] ImageExts = { ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff" };
        private const string AppFolderName = "gui_seg_onnx_gpu_video_WPF";

        private readonly InferenceSettings _cfg = new InferenceSettings();
        private YoloEngine _engine;
        private Mode _mode = Mode.Image;
        private bool _ready;

        // display
        private WriteableBitmap _wb;
        private byte[] _streamBuf;
        private int _renderPending;
        private readonly DispatcherTimer _debounce = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(300) };
        private readonly DispatcherTimer _noticeTimer = new DispatcherTimer { Interval = TimeSpan.FromSeconds(7) };
        private int _runId;

        // image mode
        private Mat _imgSrc, _imgResult;
        private string _imgName;

        // folder mode
        private readonly List<string> _folderFiles = new List<string>();
        private readonly List<Mat> _folderSrc = new List<Mat>();
        private readonly List<string> _folderNames = new List<string>();
        private Mat _folderResult;

        // stream (webcam / video)
        private CancellationTokenSource _cts;
        private Task _streamTask;
        private bool _streamRunning;
        private volatile bool _paused;
        private volatile bool _captureRequested;
        private int _streamId;
        private List<CamInfo> _cams = new List<CamInfo>();
        private int _camPos;
        private string _videoPath;

        // ---------------------------------------------------------------------------
        //  Window: dark native title bar (Windows 10 20H1+ / Windows 11)
        // ---------------------------------------------------------------------------
        [DllImport("dwmapi.dll")]
        private static extern int DwmSetWindowAttribute(IntPtr hwnd, int attr, ref int value, int size);

        private static int Rgb(byte r, byte g, byte b) => r | (g << 8) | (b << 16);

        private void ApplyDarkTitleBar()
        {
            try
            {
                IntPtr h = new WindowInteropHelper(this).Handle;
                int on = 1;
                if (DwmSetWindowAttribute(h, 20, ref on, 4) != 0) DwmSetWindowAttribute(h, 19, ref on, 4);   // immersive dark mode
                int cap = Rgb(0x0D, 0x11, 0x17); DwmSetWindowAttribute(h, 35, ref cap, 4);                   // caption colour (Win11)
                int txt = Rgb(0xE6, 0xED, 0xF3); DwmSetWindowAttribute(h, 36, ref txt, 4);                   // caption text  (Win11)
            }
            catch { }
        }

        public MainWindow()
        {
            InitializeComponent();

            Title = "Makers - YOLO Instance Segmentation WPF (ONNX) GPU";
            WindowState = WindowState.Maximized;                 // open maximized
            SourceInitialized += (s, e) => ApplyDarkTitleBar();
            Closed += OnClosed;

            _debounce.Tick += (s, e) => { _debounce.Stop(); Guard(RerunStaticAsync); };
            _noticeTimer.Tick += (s, e) => { _noticeTimer.Stop(); NoticeCard.Visibility = Visibility.Collapsed; };

            _ready = true;
            ApplyMode(Mode.Image);
            UpdateUi();
            Loaded += (s, e) => Guard(LoadDefaultModelAsync);
        }

        private void OnClosed(object sender, EventArgs e)
        {
            try { _cts?.Cancel(); } catch { }
            try { _streamTask?.Wait(1500); } catch { }
            _engine?.Dispose();
            _imgSrc?.Dispose(); _imgResult?.Dispose(); _folderResult?.Dispose();
            foreach (var m in _folderSrc) m.Dispose();
        }

        // ---------------------------------------------------------------------------
        //  helpers: errors, status, notices
        // ---------------------------------------------------------------------------
        private async void Guard(Func<Task> f)
        {
            try { await f(); }
            catch (Exception ex)
            {
                SetBusy(false);
                Notice("Something went wrong", ex.Message, Kind.Error);
                SetStatus("Error: " + ex.Message, Kind.Error);
            }
        }

        private void SafeRun(Action a)
        {
            try { a(); }
            catch (Exception ex) { Notice("Something went wrong", ex.Message, Kind.Error); SetStatus("Error: " + ex.Message, Kind.Error); }
        }

        private static Color KindColor(Kind k)
        {
            switch (k)
            {
                case Kind.Ok: return Color.FromRgb(0x10, 0xB9, 0x81);
                case Kind.Warn: return Color.FromRgb(0xF5, 0x9E, 0x0B);
                case Kind.Error: return Color.FromRgb(0xEF, 0x44, 0x44);
                default: return Color.FromRgb(0x3B, 0x82, 0xF6);
            }
        }

        private void SetStatus(string text, Kind kind = Kind.Info)
        {
            StatusText.Text = text;
            StatusDot.Fill = new SolidColorBrush(KindColor(kind));
        }

        private void SetBusy(bool busy, string text = null)
        {
            BusyBar.Visibility = busy ? Visibility.Visible : Visibility.Collapsed;
            if (busy && text != null) SetStatus(text, Kind.Info);
        }

        private void Notice(string title, string msg, Kind kind)
        {
            NoticeTitle.Text = title; NoticeMsg.Text = msg;
            NoticeAccent.Background = new SolidColorBrush(KindColor(kind));
            NoticeCard.Visibility = Visibility.Visible;
            _noticeTimer.Stop(); _noticeTimer.Start();
        }

        private void NoticeClose_Click(object sender, RoutedEventArgs e)
        {
            _noticeTimer.Stop();
            NoticeCard.Visibility = Visibility.Collapsed;
        }

        private void UpdateStats(int count, double ms, int w, int h)
        {
            StatDet.Text = "Detections: " + count;
            StatTime.Text = $"Time: {ms:F0} ms";
            StatRes.Text = $"Size: {w}×{h}";
        }

        private void ShowInfo(string text)
        {
            InfoText.Text = text;
            InfoBadge.Visibility = string.IsNullOrEmpty(text) ? Visibility.Collapsed : Visibility.Visible;
        }

        private void UpdateDeviceLabels()
        {
            if (_engine == null)
            {
                ModelNameText.Text = "(no model loaded)"; ModelInfoText.Text = "Click “Load model (ONNX)”.";
                DeviceText.Text = "Device: -"; StatDevice.Text = "Device: -";
                return;
            }
            ModelNameText.Text = _engine.ModelName;
            ModelInfoText.Text = _engine.ModelSummary;
            DeviceText.Text = "Device: " + _engine.DeviceName;
            StatDevice.Text = "Device: " + _engine.DeviceName;
            byte r = 0x10, g = 0xB9, b = 0x81;
            if (_engine.DeviceName == "CPU") { r = 0xF5; g = 0x9E; b = 0x0B; }
            DeviceChip.Background = new SolidColorBrush(Color.FromArgb(0x40, r, g, b));
        }

        private bool EnsureEngine()
        {
            if (_engine != null) return true;
            Notice("No model", "Load a YOLOv8/YOLO11-seg ONNX model first.", Kind.Warn);
            return false;
        }

        // ---------------------------------------------------------------------------
        //  Model loading
        // ---------------------------------------------------------------------------
        private async Task LoadDefaultModelAsync()
        {
            string p = Path.Combine(AppContext.BaseDirectory, "yolo11n-seg.onnx");
            if (!File.Exists(p)) p = "yolo11n-seg.onnx";
            if (!File.Exists(p)) p = Path.Combine(AppContext.BaseDirectory, "yolov8n-seg.onnx");
            if (!File.Exists(p))
            {
                SetStatus("Ready. No default model found - click “Load model (ONNX)”.", Kind.Warn);
                UpdateDeviceLabels();
                return;
            }
            await LoadModelAsync(p);
        }

        private async Task LoadModelAsync(string path)
        {
            await StopStreamAsync();
            SetBusy(true, "Loading model & warming up…");
            try
            {
                var eng = await Task.Run(() => YoloEngine.Load(path));
                var old = _engine;
                _engine = eng;
                old?.Dispose();
                UpdateDeviceLabels();
                SetStatus($"Model loaded: {eng.ModelName}  ({eng.DeviceName})", Kind.Ok);
                if (eng.FallbackReason != null)
                    Notice("Running on CPU", "CUDA is not available (" + Trunc(eng.FallbackReason, 160) + "). Install CUDA 12.x + cuDNN 9 for GPU.", Kind.Warn);
                else
                    Notice("GPU ready", "ONNX Runtime is using CUDA.", Kind.Ok);
            }
            finally { SetBusy(false); }
            await RerunStaticAsync();
        }

        private static string Trunc(string s, int n) => s.Length <= n ? s : s.Substring(0, n) + "…";

        private async void BtnLoadModel_Click(object sender, RoutedEventArgs e)
        {
            try
            {
                var dlg = new Microsoft.Win32.OpenFileDialog
                {
                    Title = "Load YOLO segmentation model (ONNX)",
                    Filter = "ONNX model (*.onnx)|*.onnx|All files (*.*)|*.*"
                };
                if (dlg.ShowDialog(this) == true) await LoadModelAsync(dlg.FileName);
            }
            catch (Exception ex)
            {
                SetBusy(false);
                Notice("Could not load model", ex.Message, Kind.Error);
                SetStatus("Model load failed: " + ex.Message, Kind.Error);
            }
        }

        // ---------------------------------------------------------------------------
        //  Parameters & overlay toggles
        // ---------------------------------------------------------------------------
        private void Param_Changed(object sender, RoutedPropertyChangedEventArgs<double> e)
        {
            if (!_ready) return;
            _cfg.Conf = (float)ConfSlider.Value;
            _cfg.MaskThr = (float)MaskSlider.Value;
            _cfg.Iou = (float)IouSlider.Value;
            _cfg.Alpha = (float)AlphaSlider.Value;
            ConfValue.Text = _cfg.Conf.ToString("F2");
            MaskValue.Text = _cfg.MaskThr.ToString("F2");
            IouValue.Text = _cfg.Iou.ToString("F2");
            AlphaValue.Text = _cfg.Alpha.ToString("F2");
            _debounce.Stop(); _debounce.Start();     // streams pick the values up live; static modes re-run
        }

        private void Toggle_Changed(object sender, RoutedEventArgs e)
        {
            if (!_ready) return;
            _cfg.ShowMasks = TglMasks.IsChecked == true;
            _cfg.ShowBoxes = TglBoxes.IsChecked == true;
            _cfg.ShowLabels = TglLabels.IsChecked == true;
            _cfg.ShowFps = TglFps.IsChecked == true;
            if (!_cfg.ShowFps) FpsBadge.Visibility = Visibility.Collapsed;
            _debounce.Stop(); _debounce.Start();
        }

        private async Task RerunStaticAsync()
        {
            if (_engine == null || _streamRunning) return;
            if (_mode == Mode.Image && _imgSrc != null) await RunImageAsync();
            else if (_mode == Mode.Folder && _folderSrc.Count > 0) await RunFolderAsync();
        }

        // ---------------------------------------------------------------------------
        //  Mode navigation
        // ---------------------------------------------------------------------------
        private async void Nav_Checked(object sender, RoutedEventArgs e)
        {
            if (!_ready) return;
            Mode m = ReferenceEquals(sender, NavWebcam) ? Mode.Webcam
                   : ReferenceEquals(sender, NavVideo) ? Mode.Video
                   : ReferenceEquals(sender, NavFolder) ? Mode.Folder : Mode.Image;
            try
            {
                await StopStreamAsync();
                ApplyMode(m);
            }
            catch (Exception ex) { Notice("Error", ex.Message, Kind.Error); }
        }

        private void ApplyMode(Mode m)
        {
            _mode = m;
            BarImage.Visibility = m == Mode.Image ? Visibility.Visible : Visibility.Collapsed;
            BarWebcam.Visibility = m == Mode.Webcam ? Visibility.Visible : Visibility.Collapsed;
            BarVideo.Visibility = m == Mode.Video ? Visibility.Visible : Visibility.Collapsed;
            BarFolder.Visibility = m == Mode.Folder ? Visibility.Visible : Visibility.Collapsed;
            FpsBadge.Visibility = Visibility.Collapsed;
            ShowInfo("");

            string key, emoji, title, desc, pIcon, pTitle, pHint;
            switch (m)
            {
                case Mode.Webcam:
                    key = "GradWebcam"; emoji = "📷"; title = "Webcam inference";
                    desc = "Live segmentation from built-in / USB cameras with FPS overlay.";
                    pIcon = "📷"; pTitle = "Camera is off"; pHint = "Click “Start Webcam”. Use Rescan / Swap Cam for multiple cameras.";
                    break;
                case Mode.Video:
                    key = "GradVideo"; emoji = "🎞️"; title = "Video inference";
                    desc = "Pick a video file; play, pause or stop with FPS overlay.";
                    pIcon = "🎞️"; pTitle = "No video selected"; pHint = "Click “Select Video”.";
                    break;
                case Mode.Folder:
                    key = "GradFolder"; emoji = "🗂️"; title = "Folder inference  (2×2 grid)";
                    desc = "Load a folder: 4 random images are segmented immediately. Shuffle for 4 new ones.";
                    pIcon = "🗂️"; pTitle = "No folder loaded"; pHint = "Click “Load Folder”.";
                    break;
                default:
                    key = "GradImage"; emoji = "🖼️"; title = "Image inference";
                    desc = "Load an image and the model runs immediately - no extra button.";
                    pIcon = "🖼️"; pTitle = "No image loaded"; pHint = "Click “Load Image” to start.";
                    break;
            }
            ModeBanner.Background = (Brush)FindResource(key);
            ModeEmoji.Text = emoji; ModeTitle.Text = title; ModeDesc.Text = desc;
            PlaceholderIcon.Text = pIcon; PlaceholderTitle.Text = pTitle; PlaceholderHint.Text = pHint;
            StatMode.Text = "Mode: " + m;

            // restore whatever this mode last produced
            Mat show = m == Mode.Image ? _imgResult : m == Mode.Folder ? _folderResult : null;
            if (show != null && !show.IsDisposed) { ShowMatUi(show); ShowInfo(m == Mode.Image ? _imgName : "2×2 grid"); }
            else ClearDisplay();

            UpdateCamLabel();
            UpdateUi();
            SetStatus("Mode: " + m, Kind.Info);
        }

        private void UpdateUi()
        {
            BtnImgClear.IsEnabled = _imgSrc != null;
            BtnImgSave.IsEnabled = _imgResult != null;

            BtnCamStart.IsEnabled = !_streamRunning;
            BtnCamStop.IsEnabled = _streamRunning;
            BtnCamCapture.IsEnabled = _streamRunning;
            BtnCamSwap.IsEnabled = _cams.Count > 1 || (_cams.Count == 0 && !_streamRunning);
            BtnCamRescan.IsEnabled = true;

            bool vidRun = _streamRunning && _mode == Mode.Video;
            BtnVidStop.IsEnabled = vidRun;
            BtnVidClear.IsEnabled = vidRun || _videoPath != null;
            bool playing = vidRun && !_paused;
            VidPlayLabel.Text = playing ? "Pause" : "Play";
            VidPlayIcon.Text = playing ? "\uE769" : "\uE768";

            BtnShuffle.IsEnabled = _folderFiles.Count > 0;
            BtnFolderClear.IsEnabled = _folderFiles.Count > 0 || _folderResult != null;
            BtnFolderSave.IsEnabled = _folderResult != null;
        }

        // ---------------------------------------------------------------------------
        //  Display helpers (WriteableBitmap, Bgr24 - same layout as the OpenCV Mat)
        // ---------------------------------------------------------------------------
        private static Mat Fit(Mat m, int maxSide, out bool owned)
        {
            int s = Math.Max(m.Width, m.Height);
            if (s <= maxSide) { owned = false; return m; }
            double f = (double)maxSide / s;
            var r = new Mat();
            Cv2.Resize(m, r, new Size((int)(m.Width * f), (int)(m.Height * f)), 0, 0, InterpolationFlags.Area);
            owned = true;
            return r;
        }

        private static void CopyBgr(Mat m, byte[] buf)
        {
            if (m.IsContinuous()) Marshal.Copy(m.Data, buf, 0, buf.Length);
            else using (var c = m.Clone()) Marshal.Copy(c.Data, buf, 0, buf.Length);
        }

        private void ShowMatUi(Mat bgr)
        {
            var disp = Fit(bgr, 3200, out bool owned);
            try
            {
                int w = disp.Width, h = disp.Height;
                var buf = new byte[w * h * 3];
                CopyBgr(disp, buf);
                UpdateBitmap(buf, w, h);
            }
            finally { if (owned) disp.Dispose(); }
        }

        private void UpdateBitmap(byte[] buf, int w, int h)
        {
            if (_wb == null || _wb.PixelWidth != w || _wb.PixelHeight != h)
            {
                _wb = new WriteableBitmap(w, h, 96, 96, PixelFormats.Bgr24, null);
                DisplayImage.Source = _wb;
            }
            _wb.WritePixels(new Int32Rect(0, 0, w, h), buf, w * 3, 0);
            PlaceholderPanel.Visibility = Visibility.Collapsed;
        }

        private void ClearDisplay()
        {
            DisplayImage.Source = null;
            _wb = null;
            PlaceholderPanel.Visibility = Visibility.Visible;
            FpsBadge.Visibility = Visibility.Collapsed;
            ShowInfo("");
            StatDet.Text = "Detections: 0"; StatTime.Text = "Time: - ms"; StatRes.Text = "Size: -";
        }

        // called from the processing thread; drops the frame if the UI is still busy (keeps latency low)
        private void PostFrame(Mat bgr, int sid, string fps, int count, double ms, string info)
        {
            if (Interlocked.CompareExchange(ref _renderPending, 1, 0) != 0) return;
            var disp = Fit(bgr, 1920, out bool owned);
            int w = disp.Width, h = disp.Height, len = w * h * 3;
            try
            {
                if (_streamBuf == null || _streamBuf.Length != len) _streamBuf = new byte[len];
                CopyBgr(disp, _streamBuf);
            }
            catch { Interlocked.Exchange(ref _renderPending, 0); return; }
            finally { if (owned) disp.Dispose(); }

            var buf = _streamBuf;
            int ow = bgr.Width, oh = bgr.Height;
            try
            {
                Dispatcher.BeginInvoke(DispatcherPriority.Render, new Action(() =>
                {
                    try
                    {
                        if (sid != Volatile.Read(ref _streamId)) return;
                        UpdateBitmap(buf, w, h);
                        FpsText.Text = fps;
                        FpsBadge.Visibility = _cfg.ShowFps ? Visibility.Visible : Visibility.Collapsed;
                        ShowInfo(info);
                        UpdateStats(count, ms, ow, oh);
                    }
                    catch { }
                    finally { Interlocked.Exchange(ref _renderPending, 0); }
                }));
            }
            catch { Interlocked.Exchange(ref _renderPending, 0); }
        }

        // ---------------------------------------------------------------------------
        //  File helpers
        // ---------------------------------------------------------------------------
        private static Mat DecodeImage(string path)
        {
            byte[] bytes = File.ReadAllBytes(path);               // unicode-safe path handling
            var m = Cv2.ImDecode(bytes, ImreadModes.Color);       // ALWAYS BGR 3-channel -> no RGB/BGR mix-ups
            if (m == null || m.Empty()) { m?.Dispose(); return null; }
            return m;
        }

        private void SaveMat(Mat m, string suggested)
        {
            if (m == null || m.IsDisposed) return;
            var dlg = new Microsoft.Win32.SaveFileDialog
            {
                Title = "Save result",
                FileName = suggested + "_" + DateTime.Now.ToString("yyyyMMdd_HHmmss"),
                Filter = "PNG image (*.png)|*.png|JPEG image (*.jpg)|*.jpg",
                DefaultExt = ".png",
                AddExtension = true,
                OverwritePrompt = true
            };
            if (dlg.ShowDialog(this) != true) return;
            string ext = Path.GetExtension(dlg.FileName);
            if (string.IsNullOrEmpty(ext)) ext = ".png";
            Cv2.ImEncode(ext, m, out byte[] data);
            File.WriteAllBytes(dlg.FileName, data);
            SetStatus("Saved: " + dlg.FileName, Kind.Ok);
            Notice("Saved", dlg.FileName, Kind.Ok);
        }

        // ===========================================================================
        //  IMAGE MODE
        // ===========================================================================
        private void BtnLoadImage_Click(object sender, RoutedEventArgs e) => Guard(LoadImageAsync);

        private async Task LoadImageAsync()
        {
            var dlg = new Microsoft.Win32.OpenFileDialog
            {
                Title = "Load image",
                Filter = "Images|" + string.Join(";", ImageExts.Select(x => "*" + x)) + "|All files (*.*)|*.*",
                InitialDirectory = Environment.GetFolderPath(Environment.SpecialFolder.MyPictures)
            };
            if (dlg.ShowDialog(this) != true) return;
            string path = dlg.FileName;

            var m = await Task.Run(() => DecodeImage(path));
            if (m == null) { Notice("Cannot read image", path, Kind.Error); return; }
            _imgSrc?.Dispose();
            _imgSrc = m;
            _imgName = Path.GetFileName(path);
            UpdateUi();
            await RunImageAsync();                      // inference runs immediately
        }

        private async Task RunImageAsync()
        {
            if (_imgSrc == null || !EnsureEngine()) return;
            int id = ++_runId;
            var eng = _engine;
            var src = _imgSrc.Clone();
            SetBusy(true, "Running inference…");
            try
            {
                var t = await Task.Run(() => { var o = eng.Process(src, _cfg, out int c, out double ms); return (o, c, ms); });
                if (id != _runId || _mode != Mode.Image) { t.o.Dispose(); return; }
                _imgResult?.Dispose();
                _imgResult = t.o;
                ShowMatUi(_imgResult);
                ShowInfo($"{_imgName}  ·  {_imgResult.Width}×{_imgResult.Height}");
                UpdateStats(t.c, t.ms, _imgResult.Width, _imgResult.Height);
                SetStatus($"Image done: {t.c} object(s) in {t.ms:F0} ms", Kind.Ok);
            }
            finally { src.Dispose(); SetBusy(false); UpdateUi(); }
        }

        private void BtnImgClear_Click(object sender, RoutedEventArgs e)
        {
            _runId++;
            _imgSrc?.Dispose(); _imgSrc = null;
            _imgResult?.Dispose(); _imgResult = null;
            ClearDisplay(); UpdateUi();
            SetStatus("Image cleared.");
        }

        private void BtnImgSave_Click(object sender, RoutedEventArgs e) => SafeRun(() => SaveMat(_imgResult, "result"));

        // ===========================================================================
        //  FOLDER MODE (2x2 grid)
        // ===========================================================================
        private void BtnLoadFolder_Click(object sender, RoutedEventArgs e) => Guard(LoadFolderAsync);
        private void BtnShuffle_Click(object sender, RoutedEventArgs e) => Guard(ShuffleAsync);
        private void BtnFolderSave_Click(object sender, RoutedEventArgs e) => SafeRun(() => SaveMat(_folderResult, "grid"));

        private async Task LoadFolderAsync()
        {
            var dlg = new Microsoft.Win32.OpenFolderDialog
            {
                Title = "Select a folder with images",
                InitialDirectory = Environment.GetFolderPath(Environment.SpecialFolder.MyPictures)
            };
            if (dlg.ShowDialog(this) != true) return;
            string folder = dlg.FolderName;

            var files = await Task.Run(() => Directory.EnumerateFiles(folder)
                .Where(f => ImageExts.Contains(Path.GetExtension(f).ToLowerInvariant())).ToList());
            if (files.Count == 0) { Notice("No images", "No supported images in: " + folder, Kind.Warn); return; }

            _folderFiles.Clear(); _folderFiles.AddRange(files);
            SetStatus($"Loaded {files.Count} images from folder.", Kind.Ok);
            UpdateUi();
            await ShuffleAsync();                       // runs immediately
        }

        private async Task ShuffleAsync()
        {
            if (_folderFiles.Count == 0) return;
            var pick = _folderFiles.OrderBy(_ => Random.Shared.Next()).Take(4).ToList();
            SetBusy(true, "Loading 4 images…");
            var loaded = await Task.Run(() =>
            {
                var l = new List<(Mat m, string n)>();
                foreach (var p in pick)
                {
                    try { var m = DecodeImage(p); if (m != null) l.Add((m, Path.GetFileName(p))); } catch { }
                }
                return l;
            });
            foreach (var m in _folderSrc) m.Dispose();
            _folderSrc.Clear(); _folderNames.Clear();
            foreach (var (m, n) in loaded) { _folderSrc.Add(m); _folderNames.Add(n); }
            await RunFolderAsync();
        }

        private async Task RunFolderAsync()
        {
            if (_folderSrc.Count == 0 || !EnsureEngine()) { SetBusy(false); return; }
            int id = ++_runId;
            var eng = _engine;
            var srcs = _folderSrc.Select(m => m.Clone()).ToList();
            SetBusy(true, "Running inference on 4 images…");
            try
            {
                var t = await Task.Run(() =>
                {
                    var tiles = new List<Mat>();
                    int total = 0; double totalMs = 0;
                    foreach (var s in srcs)
                    {
                        tiles.Add(eng.Process(s, _cfg, out int c, out double ms));
                        total += c; totalMs += ms;
                    }
                    var grid = ComposeGrid(tiles, 960, 540);       // 2x2 of 960x540 => 1920x1080 canvas, sharp
                    foreach (var tile in tiles) tile.Dispose();
                    return (grid, total, totalMs);
                });
                if (id != _runId || _mode != Mode.Folder) { t.grid.Dispose(); return; }
                _folderResult?.Dispose();
                _folderResult = t.grid;
                ShowMatUi(_folderResult);
                ShowInfo($"2×2 grid  ·  {srcs.Count} images");
                UpdateStats(t.total, t.totalMs, _folderResult.Width, _folderResult.Height);
                SetStatus($"Folder done: {t.total} object(s) in {srcs.Count} images, {t.totalMs:F0} ms total", Kind.Ok);
            }
            finally { foreach (var s in srcs) s.Dispose(); SetBusy(false); UpdateUi(); }
        }

        private static Mat ComposeGrid(List<Mat> tiles, int cw, int ch)
        {
            var canvas = new Mat(ch * 2, cw * 2, MatType.CV_8UC3, new Scalar(14, 14, 14));
            for (int i = 0; i < tiles.Count && i < 4; i++)
            {
                var t = tiles[i];
                double sc = Math.Min((double)cw / t.Width, (double)ch / t.Height);
                int nw = Math.Max(1, (int)Math.Round(t.Width * sc)), nh = Math.Max(1, (int)Math.Round(t.Height * sc));
                int x = (i % 2) * cw + (cw - nw) / 2, y = (i / 2) * ch + (ch - nh) / 2;
                using (var rs = new Mat())
                {
                    Cv2.Resize(t, rs, new Size(nw, nh), 0, 0, sc < 1 ? InterpolationFlags.Area : InterpolationFlags.Cubic);
                    using (var roi = new Mat(canvas, new Rect(x, y, nw, nh))) rs.CopyTo(roi);
                }
            }
            Cv2.Line(canvas, new Point(cw, 0), new Point(cw, ch * 2), new Scalar(70, 70, 70), 2);
            Cv2.Line(canvas, new Point(0, ch), new Point(cw * 2, ch), new Scalar(70, 70, 70), 2);
            return canvas;
        }

        private void BtnFolderClear_Click(object sender, RoutedEventArgs e)
        {
            _runId++;
            _folderFiles.Clear();
            foreach (var m in _folderSrc) m.Dispose();
            _folderSrc.Clear(); _folderNames.Clear();
            _folderResult?.Dispose(); _folderResult = null;
            ClearDisplay(); UpdateUi();
            SetStatus("Folder cleared.");
        }

        // ===========================================================================
        //  STREAMS (webcam + video) - capture/inference on a background thread
        // ===========================================================================
        private void StartStream(VideoCapture cap, bool isVideo, string info)
        {
            _cts = new CancellationTokenSource();
            var ct = _cts.Token;
            int sid = Interlocked.Increment(ref _streamId);
            _paused = false;
            _streamRunning = true;
            _streamTask = Task.Run(() => StreamLoop(cap, isVideo, sid, info, ct));
            UpdateUi();
        }

        private async Task StopStreamAsync()
        {
            var cts = _cts; var t = _streamTask;
            if (cts != null)
            {
                cts.Cancel();
                try { if (t != null) await t; } catch { }
                cts.Dispose();
            }
            _cts = null; _streamTask = null;
            _streamRunning = false; _paused = false;
            Interlocked.Increment(ref _streamId);       // invalidates any frame still queued for the UI
            Interlocked.Exchange(ref _renderPending, 0);
            FpsBadge.Visibility = Visibility.Collapsed;
            UpdateUi();
        }

        private void StreamLoop(VideoCapture cap, bool isVideo, int sid, string info, CancellationToken ct)
        {
            var frame = new Mat();
            var sw = new Stopwatch();
            double fpsEma = 0;
            int fails = 0;
            double srcFps = isVideo ? cap.Fps : 0;
            if (double.IsNaN(srcFps) || srcFps < 1) srcFps = 30;
            double interval = 1000.0 / srcFps;
            try
            {
                while (!ct.IsCancellationRequested)
                {
                    if (_paused) { Thread.Sleep(30); continue; }
                    sw.Restart();

                    if (!cap.Read(frame) || frame.Empty())
                    {
                        if (isVideo) break;                       // end of file
                        if (++fails > 100) break;
                        Thread.Sleep(10);
                        continue;
                    }
                    fails = 0;

                    var eng = _engine;
                    if (eng == null) { Thread.Sleep(30); continue; }

                    Mat output; int cnt; double ms;
                    try { output = eng.Process(frame, _cfg, out cnt, out ms); }
                    catch (ObjectDisposedException) { continue; }
                    catch (Exception ex)
                    {
                        string msg = ex.Message;
                        Dispatcher.BeginInvoke(new Action(() => Notice("Inference error", msg, Kind.Error)));
                        break;
                    }

                    if (_captureRequested)
                    {
                        _captureRequested = false;
                        SaveCapture(output);
                    }

                    double inst = 1000.0 / Math.Max(1.0, sw.Elapsed.TotalMilliseconds);
                    fpsEma = fpsEma <= 0 ? inst : fpsEma * 0.9 + inst * 0.1;
                    PostFrame(output, sid, $"FPS {fpsEma:F1}", cnt, ms, info);
                    output.Dispose();

                    if (isVideo)
                    {
                        double left = interval - sw.Elapsed.TotalMilliseconds;   // do not play faster than the source fps
                        if (left > 1) Thread.Sleep((int)left);
                    }
                }
            }
            catch { }
            finally
            {
                try { cap.Release(); cap.Dispose(); } catch { }
                frame.Dispose();
                try
                {
                    Dispatcher.BeginInvoke(new Action(() =>
                    {
                        if (sid != Volatile.Read(ref _streamId)) return;     // already replaced/stopped by user
                        _streamRunning = false; _paused = false;
                        FpsBadge.Visibility = Visibility.Collapsed;
                        UpdateUi();
                        SetStatus(isVideo ? "Video finished / stopped." : "Webcam stopped.");
                    }));
                }
                catch { }
            }
        }

        private void SaveCapture(Mat annotated)
        {
            try
            {
                string dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.MyPictures), AppFolderName);
                Directory.CreateDirectory(dir);
                string path = Path.Combine(dir, "capture_" + DateTime.Now.ToString("yyyyMMdd_HHmmss") + ".png");
                Cv2.ImEncode(".png", annotated, out byte[] data);
                File.WriteAllBytes(path, data);
                Dispatcher.BeginInvoke(new Action(() =>
                {
                    SetStatus("Captured: " + path, Kind.Ok);
                    Notice("Captured", path, Kind.Ok);
                }));
            }
            catch (Exception ex)
            {
                string msg = ex.Message;
                Dispatcher.BeginInvoke(new Action(() => Notice("Capture failed", msg, Kind.Error)));
            }
        }

        // ===========================================================================
        //  WEBCAM MODE
        // ===========================================================================
        private void BtnCamStart_Click(object sender, RoutedEventArgs e) => Guard(CamStartAsync);
        private void BtnCamStop_Click(object sender, RoutedEventArgs e) => Guard(async () => { await StopStreamAsync(); SetStatus("Webcam stopped."); });
        private void BtnCamClear_Click(object sender, RoutedEventArgs e) => Guard(async () => { await StopStreamAsync(); ClearDisplay(); SetStatus("Cleared."); });
        private void BtnCamRescan_Click(object sender, RoutedEventArgs e) => Guard(RescanCamerasAsync);
        private void BtnCamSwap_Click(object sender, RoutedEventArgs e) => Guard(CamSwapAsync);
        private void BtnCamCapture_Click(object sender, RoutedEventArgs e)
        {
            if (_streamRunning) _captureRequested = true;
        }

        private void UpdateCamLabel()
        {
            if (_mode != Mode.Webcam) return;
            if (_cams.Count > 0 && _camPos < _cams.Count)
                ModeDesc.Text = $"Camera {_camPos + 1}/{_cams.Count}: {_cams[_camPos].Name}";
        }

        private async Task CamStartAsync()
        {
            if (!EnsureEngine() || _streamRunning) return;
            if (_cams.Count == 0) await RescanCamerasAsync();
            if (_cams.Count == 0) { Notice("No webcam", "No camera found. Check privacy settings (desktop apps may use the camera) and press Rescan.", Kind.Warn); return; }
            await OpenCameraAsync(_camPos);
        }

        private async Task OpenCameraAsync(int pos)
        {
            var cam = _cams[pos];
            SetBusy(true, "Opening " + cam.Name + "…");
            VideoCapture cap = null;
            try
            {
                cap = await Task.Run(() =>
                {
                    var c = new VideoCapture(cam.Index, VideoCaptureAPIs.DSHOW);
                    if (!c.IsOpened()) { c.Dispose(); return null; }
                    c.Set(VideoCaptureProperties.FrameWidth, 1280);
                    c.Set(VideoCaptureProperties.FrameHeight, 720);
                    return c;
                });
            }
            finally { SetBusy(false); }
            if (cap == null) { Notice("Cannot open camera", cam.Name, Kind.Error); return; }
            UpdateCamLabel();
            StartStream(cap, false, cam.Name);
            SetStatus("Webcam running: " + cam.Name, Kind.Ok);
        }

        private async Task CamSwapAsync()
        {
            if (_cams.Count == 0) await RescanCamerasAsync();
            if (_cams.Count < 2) { Notice("Swap Cam", _cams.Count == 0 ? "No camera found." : "Only one camera detected.", Kind.Info); return; }
            bool wasRunning = _streamRunning;
            if (wasRunning) await StopStreamAsync();
            _camPos = (_camPos + 1) % _cams.Count;
            UpdateCamLabel();
            if (wasRunning) await OpenCameraAsync(_camPos);
            else SetStatus("Selected: " + _cams[_camPos].Name);
        }

        // friendly names from Windows (best effort - falls back to "Camera N")
        private static List<string> QueryCameraNames()
        {
            var l = new List<string>();
            try
            {
                using (var s = new System.Management.ManagementObjectSearcher(
                    "SELECT Name FROM Win32_PnPEntity WHERE PNPClass='Camera' OR PNPClass='Image'"))
                {
                    foreach (System.Management.ManagementBaseObject o in s.Get())
                    {
                        var n = o["Name"] as string;
                        if (!string.IsNullOrWhiteSpace(n)) l.Add(n);
                        o.Dispose();
                    }
                }
            }
            catch { }
            return l;
        }

        private async Task RescanCamerasAsync()
        {
            SetBusy(true, "Scanning cameras…");
            try
            {
                int active = (_streamRunning && _cams.Count > _camPos) ? _cams[_camPos].Index : -1;
                var scan = await Task.Run(() =>
                {
                    var names = QueryCameraNames();
                    var l = new List<int>();
                    for (int i = 0; i < 6; i++)
                    {
                        if (i == active) { l.Add(i); continue; }
                        try { using (var c = new VideoCapture(i, VideoCaptureAPIs.DSHOW)) if (c.IsOpened()) l.Add(i); } catch { }
                    }
                    return (names, l);
                });

                int prevIndex = (_cams.Count > _camPos) ? _cams[_camPos].Index : -1;
                _cams = scan.l.Select((idx, n) => new CamInfo { Index = idx, Name = n < scan.names.Count ? scan.names[n] : "Camera " + idx }).ToList();
                int keep = _cams.FindIndex(c => c.Index == prevIndex);
                _camPos = keep >= 0 ? keep : 0;
                UpdateCamLabel();
                SetStatus(_cams.Count == 0 ? "No camera found." : $"Found {_cams.Count} camera(s).", _cams.Count == 0 ? Kind.Warn : Kind.Ok);
            }
            finally { SetBusy(false); UpdateUi(); }
        }

        // ===========================================================================
        //  VIDEO MODE
        // ===========================================================================
        private void BtnVidSelect_Click(object sender, RoutedEventArgs e) => Guard(SelectVideoAsync);
        private void BtnVidPlay_Click(object sender, RoutedEventArgs e) => Guard(PlayPauseAsync);
        private void BtnVidStop_Click(object sender, RoutedEventArgs e) => Guard(async () => { await StopStreamAsync(); SetStatus("Video stopped."); });
        private void BtnVidClear_Click(object sender, RoutedEventArgs e) => Guard(async () =>
        {
            await StopStreamAsync();
            _videoPath = null; ClearDisplay(); UpdateUi(); SetStatus("Video cleared.");
        });

        private async Task SelectVideoAsync()
        {
            if (!EnsureEngine()) return;
            var dlg = new Microsoft.Win32.OpenFileDialog
            {
                Title = "Select video",
                Filter = "Videos|*.mp4;*.avi;*.mov;*.mkv;*.wmv;*.webm|All files (*.*)|*.*",
                InitialDirectory = Environment.GetFolderPath(Environment.SpecialFolder.MyVideos)
            };
            if (dlg.ShowDialog(this) != true) return;
            _videoPath = dlg.FileName;
            await StartVideoAsync();
        }

        private async Task StartVideoAsync()
        {
            await StopStreamAsync();
            if (_videoPath == null) return;
            var path = _videoPath;
            var cap = await Task.Run(() => { var c = new VideoCapture(path); if (!c.IsOpened()) { c.Dispose(); return null; } return c; });
            if (cap == null) { Notice("Cannot open video", path, Kind.Error); return; }
            StartStream(cap, true, Path.GetFileName(path));
            SetStatus("Playing: " + Path.GetFileName(path), Kind.Ok);
        }

        private async Task PlayPauseAsync()
        {
            if (!EnsureEngine()) return;
            if (_videoPath == null) { await SelectVideoAsync(); return; }
            if (_streamRunning && _mode == Mode.Video)
            {
                _paused = !_paused;
                UpdateUi();
                SetStatus(_paused ? "Paused." : "Playing…");
                return;
            }
            await StartVideoAsync();            // stopped or finished -> restart from the beginning
        }
    }
}