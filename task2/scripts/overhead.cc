// Local Gazebo Classic sensor logger. Images never enter the robot's ROS graph.
#include <gazebo/plugins/CameraPlugin.hh>
#include <gazebo/sensors/CameraSensor.hh>
#include <gazebo/sensors/Sensor.hh>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <filesystem>
#include <iomanip>
#include <sstream>

namespace gazebo {
class OverheadLog final : public CameraPlugin {
  std::filesystem::path dest;
  int count = 0;
 public:
  void Load(sensors::SensorPtr sensor, sdf::ElementPtr config) override {
    dest = config->Get<std::string>("directory");
    if (!std::filesystem::is_directory(dest))
      gzthrow("No recording directory");
    CameraPlugin::Load(sensor, config);
  }

  void OnNewFrame(const unsigned char *pixels, unsigned width, unsigned height,
                  unsigned depth, const std::string &format) override {
    if (!parentSensor || depth != 3 || format != "R8G8B8" || !pixels) return;
    const auto stamp = parentSensor->LastMeasurementTime();
    const auto ns = stamp.sec * 1000000000LL + stamp.nsec;
    if (ns <= 0) return;
    std::ostringstream name;
    name << std::setw(18) << std::setfill('0') << ns << ".jpg";
    const auto file = dest / name.str();
    cv::Mat bgr;
    cv::cvtColor(cv::Mat(height, width, CV_8UC3, const_cast<unsigned char*>(pixels)),
                 bgr, cv::COLOR_RGB2BGR);
    if (!cv::imwrite(file.string(), bgr, {cv::IMWRITE_JPEG_QUALITY, 96}))
      gzthrow("Could not save frame");
    if (++count % 200 == 1) gzmsg << "Overhead frame " << count << " at " << stamp << std::endl;
  }
};
GZ_REGISTER_SENSOR_PLUGIN(OverheadLog)
}
