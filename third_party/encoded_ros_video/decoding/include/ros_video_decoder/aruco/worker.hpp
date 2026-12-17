#pragma once

#include "ros_video_decoder/aruco/processor.hpp"
#include "ros_video_decoder/decoder.hpp"
#include <condition_variable>
#include <mutex>
#include <rclcpp/clock.hpp>
#include <thread>

namespace ros_video_decoder::aruco {
class Worker final : public ArucoWorker {
  public:
    Worker(ArucoProcessor processor, rclcpp::Clock::SharedPtr clock,
           std::function<void(VisionResult)> onResult,
           std::function<void(const std::string&)> onError);
    ~Worker() override;

    void submit(Image::ConstSharedPtr frame) override;

  private:
    void run();

    ArucoProcessor m_processor;
    rclcpp::Clock::SharedPtr m_clock;
    std::function<void(VisionResult)> m_onResult;
    std::function<void(const std::string&)> m_onError;

    std::mutex m_mutex;
    std::condition_variable m_ready;
    Image::ConstSharedPtr m_pending;
    SteadyClock::time_point m_arrival;
    bool m_stopping = false;

    std::thread m_thread;
};
} // namespace ros_video_decoder::aruco
