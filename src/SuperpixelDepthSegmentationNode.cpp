// #include <ros/init.h>
// #include <ros/node_handle.h>

#include <superpixels/SuperpixelDepthSegmenter.h>
#include <segmented_planes_terrain_model/SegmentedPlanesTerrainModelRos.h>

int main(int argc, char** argv) 
{
    rclcpp::init(argc, argv);
    rclcpp::Node::SharedPtr nodePtr = rclcpp::Node::make_shared("superpixel_depth_segmentation_node",
                                                                rclcpp::NodeOptions()
                                                                .allow_undeclared_parameters(true)
                                                                .automatically_declare_parameters_from_overrides(true));


    // std::string config_path;
    // config_path = nodePtr->get_parameter("config_path").as_string();

    // bool terrain_receiver = nodePtr->get_parameter("terrain_receiver").as_bool();

    SuperpixelDepthSegmenter superpixel_segmenter = SuperpixelDepthSegmenter(nodePtr); // , config_path

    // dynamic_reconfigure::Server<superpixels::ParametersConfig> server;
    // dynamic_reconfigure::Server<superpixels::ParametersConfig>::CallbackType serverCallback;

    // serverCallback = boost::bind(&SuperpixelDepthSegmenter::reconfigureCallback, superpixel_segmenter, _1, _2);
    // server.setCallback(serverCallback);
    
    // to visualize regions 
    // if (terrain_receiver)
    // {
    //     RCLCPP_INFO_STREAM(nodePtr->get_logger(), "Terrain receiver is enabled. Will visualize regions.");
    //     switched_model::SegmentedPlanesTerrainModelRos * terrain_model = new switched_model::SegmentedPlanesTerrainModelRos(nodePtr);

    // } else
    // {
    //     RCLCPP_INFO_STREAM(nodePtr->get_logger(), "Terrain receiver is disabled. Will not visualize regions.");
    // }

    // Event-driven: segment each new floor image as soon as it (and its floor points) arrive, with no loop
    // rate. A frame that arrives while one is being segmented replaces any older unprocessed one, so the
    // node always works on the latest frame and never segments the same frame twice.
    // loop_rate_hz > 0 restores the old fixed-rate loop (segment the latest frame at that rate, new or not),
    // for reference runs of the old configuration.
    const double loopRate = nodePtr->get_parameter_or<double>("loop_rate_hz", 0.0);
    if (loopRate > 0.0)
    {
        rclcpp::Rate loop_rate(loopRate);
        while (rclcpp::ok())
        {
            superpixel_segmenter.run();
            if (superpixel_segmenter.lastRunOk())
                superpixel_segmenter.visualize();
            rclcpp::spin_some(nodePtr);
            loop_rate.sleep();
        }
        return 0;
    }
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(nodePtr);
    while (rclcpp::ok())
    {
        executor.spin_once(std::chrono::milliseconds(5));
        executor.spin_some();
        if (!superpixel_segmenter.frameReady())
            continue;

        superpixel_segmenter.run();

        // Publish outputs (regions, tokens; debug images only with subscribers)
        if (superpixel_segmenter.lastRunOk())
            superpixel_segmenter.visualize();
    }
    return 0;
}