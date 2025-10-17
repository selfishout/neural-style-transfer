"""Demo for Neural Style Transfer"""

from style_transfer import StyleTransfer

def main():
    print("=" * 70)
    print("Neural Style Transfer Demo")
    print("=" * 70)
    
    print("\nInitializing style transfer...")
    st = StyleTransfer()
    
    print("\n✓ Ready for style transfer!")
    print("\nUsage:")
    print("  st = StyleTransfer()")
    print("  result = st.transfer_style('content.jpg', 'style.jpg')")
    print("  st.save_image(result, 'output.jpg')")
    
    print("\nParameters:")
    print("  • alpha: Style weight (0=content only, 1=style only)")
    print("  • num_steps: Optimization steps (more = better quality)")

if __name__ == "__main__":
    main()

