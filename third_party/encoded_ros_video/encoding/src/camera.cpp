#include "ros_video_encoder/camera.hpp"

#include <sstream>
#include <stdexcept>

namespace ros_video_encoder {
std::string capturePipeline(const CameraSettings& settings) {
    const auto& [width, height, fps, bitrate, codec] = settings;
    if (codec != "h264") {
        throw std::invalid_argument("Unsupported video codec '" + codec + "'. Supported codec: h264");
    }

    if (width <= 0 || height <= 0 || width % 2 || height % 2) {
        throw std::invalid_argument("NV12 requires positive, even dimensions");
    }

    if (fps <= 0 || bitrate <= 0 || bitrate > 20000000) {
        throw std::invalid_argument("fps must be positive and bitrate_bps must be between 1 and 20000000");
    }

    // divide before comparing so even int64 parameter extremes cannot overflow
    const auto rows = (height - 1) / 16 + 1;
    const auto cols = (width - 1) / 16 + 1;
    if (cols > 8192 / rows || fps > 245760 / (rows * cols)) {
        throw std::invalid_argument("Resolution and fps exceed H.264 level 4.0");
    }

    const auto macroblocks = rows * cols;
    // level limits cover macroblocks per frame, per second and bitrate
    const auto level = macroblocks <= 3600 && fps <= 108000 / macroblocks && bitrate <= 14000000
        ? "3.1" : "4";
    std::ostringstream pipeline;
    pipeline << "libcamerasrc ! video/x-raw,format=NV12,width=" << width << ",height=" << height
             << ",framerate=" << fps << "/1,colorimetry=bt709,interlace-mode=progressive"
             << " ! v4l2h264enc extra-controls=\"controls,video_bitrate=" << bitrate
             << ",h264_i_frame_period=" << fps << "\""
             << " ! video/x-h264,profile=baseline,level=(string)" << level << " ! " << packet_sink;
    return pipeline.str();
}

std::string opticalFrame(const std::string& node_namespace) {
    return node_namespace == "/" ? "camera_optical_frame"
                                 : node_namespace.substr(1) + "/camera_optical_frame";
}

bool isH264Keyframe(const std::vector<std::uint8_t>& data) {
    // scan Annex B start codes for an IDR slice (NAL type 5)
    for (std::size_t i = 3; i < data.size(); ++i) {
        if (data[i - 3] == 0 && data[i - 2] == 0 && data[i - 1] == 1 && (data[i] & 0x1f) == 5) {
            return true;
        }
    }

    return false;
}
} // namespace ros_video_encoder
