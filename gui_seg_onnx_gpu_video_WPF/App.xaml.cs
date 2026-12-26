using System.Windows;

namespace gui_seg_onnx_gpu_video_WPF
{
    // Boilerplate only. All real logic lives in MainWindow.xaml.cs (single logic file).
    public partial class App : Application
    {
        public App()
        {
            // last-resort safety net: show the error instead of silently crashing
            DispatcherUnhandledException += (s, e) =>
            {
                MessageBox.Show(e.Exception.Message, "Makers - YOLO Instance Segmentation WPF",
                                MessageBoxButton.OK, MessageBoxImage.Error);
                e.Handled = true;
            };
        }
    }
}