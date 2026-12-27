import { useEffect, useRef } from 'react'
import lottie, { type AnimationItem } from 'lottie-web'

interface LottieOrbProps {
  animationData: object
  size?: number
  speed?: number
  loop?: boolean
  className?: string
  ariaLabel?: string
}

/**
 * Lightweight React wrapper around airbnb/lottie-web.
 * Respects prefers-reduced-motion automatically.
 */
export function LottieOrb({
  animationData,
  size = 28,
  speed = 1,
  loop = true,
  className,
  ariaLabel,
}: LottieOrbProps) {
  const containerRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    const el = containerRef.current
    if (!el) return

    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches

    const anim: AnimationItem = lottie.loadAnimation({
      container: el,
      renderer: 'svg',
      loop: prefersReduced ? false : loop,
      autoplay: !prefersReduced,
      animationData,
    })
    anim.setSpeed(speed)
    if (prefersReduced) {
      anim.goToAndStop(18, true)
    }

    return () => {
      anim.destroy()
    }
  }, [animationData, loop, speed])

  return (
    <div
      ref={containerRef}
      className={className}
      role={ariaLabel ? 'img' : undefined}
      aria-label={ariaLabel}
      aria-hidden={ariaLabel ? undefined : true}
      style={{ width: size, height: size, flexShrink: 0 }}
    />
  )
}
