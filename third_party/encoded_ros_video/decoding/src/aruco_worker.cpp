#include "ros_video_decoder/aruco/worker.hpp"
#include <stdexcept>
#include <utility>

namespace ros_video_decoder {
std::unique_ptr<ArucoWorker> ArucoWorker::create(
    const std::string& configPath, bool useSimTime, ArucoOutputs outputs,
    std::shared_ptr<rclcpp::Clock> clock, std::function<void(VisionResult)> onResult,
    std::function<void(const std::string&)> onError) {
    return std::make_unique<aruco::Worker>(
        ArucoProcessor(loadConfig(configPath), useSimTime, outputs), std::move(clock),
        std::move(onResult), std::move(onError));
}
} // namespace ros_video_decoder

namespace ros_video_decoder::aruco {
Worker::Worker(ArucoProcessor processor, rclcpp::Clock::SharedPtr clock,
               std::function<void(VisionResult)> onResult,
               std::function<void(const std::string&)> onError)
    : m_processor(std::move(processor)), m_clock(std::move(clock)),
      m_onResult(std::move(onResult)), m_onError(std::move(onError)) {
    if (!m_clock || !m_onResult || !m_onError) {
        throw std::invalid_argument("ArUco worker requires a clock and both callbacks");
    }

    m_thread = std::thread(&Worker::run, this);
}

Worker::~Worker() {
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_stopping = true;
    }
    m_ready.notify_one();
    m_thread.join();
}

void Worker::submit(Image::ConstSharedPtr frame) {
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        // replace pending frame; avoid backlog
        m_pending = std::move(frame);
        m_arrival = SteadyClock::now();
    }
    m_ready.notify_one();
}

void Worker::run() {
    const auto times = [this] {
        return FrameTimes{SteadyClock::now(), m_clock->now().nanoseconds()};
    };
    try {
        for (;;) {
            Image::ConstSharedPtr frame;
            SteadyClock::time_point arrival;
            {
                std::unique_lock<std::mutex> lock(m_mutex);
                // wake during stream gaps to check for stale frames
                m_ready.wait_for(lock, std::chrono::milliseconds(50),
                                 [this] { return m_stopping || m_pending; });
                if (m_stopping) {
                    return;
                }

                frame = std::move(m_pending);
                arrival = m_arrival;
            }
            auto result = frame ? m_processor.receive(frame, arrival, times)
                                : m_processor.poll(times());
            if (result.m_image || result.m_observations) {
                m_onResult(std::move(result));
            }
        }
    } catch (const std::exception& error) {
        m_onError(error.what());
    }
}
} // namespace ros_video_decoder::aruco
